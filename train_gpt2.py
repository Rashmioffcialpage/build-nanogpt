"""
Training loop, following the original's real recipe: linear warmup +
cosine decay LR schedule, gradient accumulation to hit a target token
batch size regardless of how many sequences fit in memory at once,
global-norm gradient clipping, and the decay/no-decay weight-decay split
from GPT.configure_optimizers.

DDP (multi-GPU) support is included, gated behind the same RANK/WORLD_SIZE
env vars torchrun sets, exactly as in the original -- but it is UNTESTED
here (this machine has one device). See DESIGN.md.
"""

import math
import os
import time

import torch
import torch.nn.functional as F
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from dataloader import DataLoaderLite
from model import GPT, GPTConfig

# ---- DDP setup (no-op on a single device) ----
ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    assert torch.cuda.is_available()
    init_process_group(backend="nccl")
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
else:
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

device_type = "cuda" if device.startswith("cuda") else device
print(f"using device: {device}")

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/edufineweb")
    parser.add_argument("--B", type=int, default=8, help="micro-batch size (sequences per forward pass)")
    parser.add_argument("--T", type=int, default=256, help="sequence length")
    parser.add_argument("--total-batch-size", type=int, default=8192, help="target tokens per optimizer step")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--log-dir", default="log")
    args = parser.parse_args()

    max_lr = args.max_lr
    min_lr = max_lr * args.min_lr_ratio

    def get_lr(it):
        if it < args.warmup_steps:
            return max_lr * (it + 1) / args.warmup_steps
        if it > args.max_steps:
            return min_lr
        decay_ratio = (it - args.warmup_steps) / (args.max_steps - args.warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (max_lr - min_lr)

    assert args.total_batch_size % (args.B * args.T * ddp_world_size) == 0, (
        "total_batch_size must be divisible by B * T * world_size"
    )
    grad_accum_steps = args.total_batch_size // (args.B * args.T * ddp_world_size)
    if master_process:
        print(f"total desired batch size: {args.total_batch_size} tokens")
        print(f"=> grad accumulation steps: {grad_accum_steps}")

    train_loader = DataLoaderLite(args.B, args.T, args.data_dir, "train", ddp_rank, ddp_world_size)
    val_loader = DataLoaderLite(args.B, args.T, args.data_dir, "val", ddp_rank, ddp_world_size)

    torch.set_float32_matmul_precision("high")

    config = GPTConfig(n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(config)
    model.to(device)
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
        raw_model = model.module

    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay, learning_rate=max_lr, betas=(0.9, 0.95), device_type=device_type
    )

    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, "log.txt")
    with open(log_path, "w"):
        pass

    for step in range(args.max_steps):
        t0 = time.time()
        last_step = step == args.max_steps - 1

        if step % args.eval_every == 0 or last_step:
            model.eval()
            val_loader.reset()
            with torch.no_grad():
                val_loss_accum = 0.0
                val_steps = 10
                for _ in range(val_steps):
                    x, y = val_loader.next_batch()
                    x, y = x.to(device), y.to(device)
                    _, loss = model(x, y)
                    val_loss_accum += loss.detach() / val_steps
            if master_process:
                print(f"step {step:4d} | val loss: {val_loss_accum.item():.4f}")
                with open(log_path, "a") as f:
                    f.write(f"{step} val {val_loss_accum.item():.4f}\n")

        model.train()
        optimizer.zero_grad()
        loss_accum = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device), y.to(device)
            if ddp:
                model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            logits, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        optimizer.step()
        if device_type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        dt = t1 - t0
        tokens_per_sec = (args.B * args.T * grad_accum_steps * ddp_world_size) / dt

        if master_process:
            print(
                f"step {step:4d} | loss: {loss_accum.item():.6f} | lr: {lr:.4e} | "
                f"norm: {norm:.4f} | dt: {dt*1000:.1f}ms | tok/sec: {tokens_per_sec:.1f}"
            )
            with open(log_path, "a") as f:
                f.write(f"{step} train {loss_accum.item():.6f}\n")

    if master_process:
        torch.save(raw_model.state_dict(), os.path.join(args.log_dir, "model.pt"))
        print(f"saved checkpoint to {args.log_dir}/model.pt")

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
