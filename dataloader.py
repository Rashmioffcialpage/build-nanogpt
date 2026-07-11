import os

import numpy as np
import torch


def load_shard(path):
    npt = np.load(path).astype(np.int32)
    return torch.tensor(npt, dtype=torch.long)


class DataLoaderLite:
    """Reads uint16 token shards sequentially, one (B, T) batch at a time,
    wrapping across shards and back to the start when exhausted."""

    def __init__(self, B, T, data_dir, split, process_rank=0, num_processes=1):
        self.B, self.T = B, T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {"train", "val"}

        shards = sorted(f for f in os.listdir(data_dir) if split in f and f.endswith(".npy"))
        assert len(shards) > 0, f"no shards found for split {split} in {data_dir}"
        self.shards = [os.path.join(data_dir, s) for s in shards]
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_shard(self.shards[self.current_shard])
        self.current_pos = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_pos: self.current_pos + B * T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)

        self.current_pos += B * T * self.num_processes
        if self.current_pos + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_shard(self.shards[self.current_shard])
            self.current_pos = B * T * self.process_rank

        return x, y
