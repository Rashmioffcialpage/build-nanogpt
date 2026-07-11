"""
Tokenizes real documents from FineWeb-Edu (the same dataset the original
build-nanogpt trains on) into uint16 token shards, using the real GPT-2 BPE
tokenizer (tiktoken).

The original streams the full 10B-token sample ("sample-10BT") across
~100 shards of 100M tokens each -- meant for a multi-GPU cloud box.
--target-tokens here defaults to 10M (1000x smaller), which tokenizes in
under a minute and trains in a reasonable time on a laptop CPU/MPS, while
using the exact same dataset, tokenizer, and shard format as the original.
Point --target-tokens at a bigger number if you have a bigger machine.
"""

import argparse
import os

import numpy as np
import tiktoken
from datasets import load_dataset

SHARD_SIZE = 1_000_000  # tokens per shard (original: 100_000_000)

enc = tiktoken.get_encoding("gpt2")
EOT = enc._special_tokens["<|endoftext|>"]


def tokenize_doc(doc):
    tokens = [EOT]
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token ids don't fit in uint16"
    return tokens_np.astype(np.uint16)


def write_shard(path, tokens):
    np.save(path, tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-tokens", type=int, default=10_000_000)
    parser.add_argument("--out-dir", default="data/edufineweb")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    shard_index = 0
    buffer = np.empty((SHARD_SIZE,), dtype=np.uint16)
    buffer_pos = 0
    total_tokens = 0

    for doc in ds:
        tokens = tokenize_doc(doc)
        i = 0
        while i < len(tokens):
            space = SHARD_SIZE - buffer_pos
            take = min(space, len(tokens) - i)
            buffer[buffer_pos:buffer_pos + take] = tokens[i:i + take]
            buffer_pos += take
            i += take
            total_tokens += take

            if buffer_pos == SHARD_SIZE:
                split = "val" if shard_index == 0 else "train"
                path = os.path.join(args.out_dir, f"edufineweb_{split}_{shard_index:06d}.npy")
                write_shard(path, buffer)
                print(f"wrote {path} ({SHARD_SIZE:,} tokens, {total_tokens:,} total so far)")
                shard_index += 1
                buffer_pos = 0

        if total_tokens >= args.target_tokens:
            break

    if buffer_pos > 0:
        split = "val" if shard_index == 0 else "train"
        path = os.path.join(args.out_dir, f"edufineweb_{split}_{shard_index:06d}.npy")
        write_shard(path, buffer[:buffer_pos])
        print(f"wrote {path} ({buffer_pos:,} tokens, {total_tokens:,} total)")

    print(f"done: {total_tokens:,} tokens tokenized with real GPT-2 BPE from real FineWeb-Edu documents")

    # The HF `datasets` streaming+parquet backend can hang indefinitely during
    # generator/session teardown after an early `break` out of the iterator
    # (observed directly: shards were correctly written to disk in seconds,
    # but the process then sat idle for hours). All work is done and flushed
    # to disk at this point, so skip Python's normal cleanup and exit now.
    import sys
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
