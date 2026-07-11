"""
HellaSwag eval: a commonsense-reasoning benchmark where the model has to
pick which of 4 candidate sentence completions is most likely, by
comparing average per-token cross-entropy across the 4 continuations
(lower loss on the correct ending = win). Real GPT-2 (124M) scores ~29.4%
on this (random guessing is 25%); this script can reproduce that number
against real GPT-2 weights, or evaluate any checkpoint trained by
train_gpt2.py.
"""

import argparse
import json
import os
import urllib.request

import tiktoken
import torch
import torch.nn.functional as F

HELLASWAGS = {
    "val": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
}

enc = tiktoken.get_encoding("gpt2")


def download(split, cache_dir="data/hellaswag"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"hellaswag_{split}.jsonl")
    if not os.path.exists(path):
        print(f"downloading {HELLASWAGS[split]} -> {path}")
        urllib.request.urlretrieve(HELLASWAGS[split], path)
    return path


def render_example(example):
    ctx = example["ctx"]
    label = int(example["label"])
    endings = example["endings"]

    ctx_tokens = enc.encode(ctx)
    tok_rows, mask_rows = [], []
    for end in endings:
        end_tokens = enc.encode(" " + end)
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))

    max_len = max(len(r) for r in tok_rows)
    tokens = torch.zeros((4, max_len), dtype=torch.long)
    mask = torch.zeros((4, max_len), dtype=torch.long)
    for i, (row, mrow) in enumerate(zip(tok_rows, mask_rows)):
        tokens[i, : len(row)] = torch.tensor(row)
        mask[i, : len(mrow)] = torch.tensor(mrow)

    return tokens, mask, label


@torch.no_grad()
def evaluate(model, device, limit=None, split="val"):
    path = download(split)

    n_correct, n_total = 0, 0
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            example = json.loads(line)
            tokens, mask, label = render_example(example)
            tokens, mask = tokens.to(device), mask.to(device)

            logits, _ = model(tokens)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_tokens = tokens[:, 1:].contiguous()
            flat_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_tokens = shift_tokens.view(-1)
            losses = F.cross_entropy(flat_logits, flat_tokens, reduction="none")
            losses = losses.view(tokens.size(0), -1)

            shift_mask = mask[:, 1:].contiguous()
            masked_losses = losses * shift_mask
            sum_loss = masked_losses.sum(dim=1)
            avg_loss = sum_loss / shift_mask.sum(dim=1)

            pred = avg_loss.argmin().item()
            n_correct += int(pred == label)
            n_total += 1

    return n_correct, n_total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="'gpt2' for real pretrained weights, or a path to a checkpoint")
    parser.add_argument("--limit", type=int, default=200, help="number of examples to evaluate (full val set is 10042)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    from model import GPT

    if args.model in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}:
        model = GPT.from_pretrained(args.model)
    else:
        from model import GPTConfig
        model = GPT(GPTConfig())
        model.load_state_dict(torch.load(args.model, map_location=device))

    model.to(device)
    model.eval()

    n_correct, n_total = evaluate(model, device, limit=args.limit)
    print(f"{args.model}: {n_correct}/{n_total} = {n_correct/n_total:.4f} accuracy (random baseline: 0.25)")


if __name__ == "__main__":
    main()
