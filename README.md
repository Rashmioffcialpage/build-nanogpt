# build-nanogpt

A from-scratch reproduction of GPT-2's architecture, tokenizer, training
recipe, and eval — re-implementing
[karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) in a
form that's actually runnable and verifiable on a laptop, without a
multi-GPU cloud box.

The original trains real GPT-2 (124M) on 10B real tokens in "~1hr and ~$10"
on a cloud GPU box. This repo doesn't claim to have replicated that run —
it reproduces the same architecture, tokenizer, dataset, and training
recipe faithfully, and verifies correctness two ways that don't need a
GPU cluster: loading real GPT-2 weights into this implementation, and
running the full pipeline end-to-end at a scale that finishes on a laptop.
See [DESIGN.md](DESIGN.md) for exactly what's real vs. intentionally
scaled down, and for a real bug (an 8-hour hang) found and fixed while
testing this.

## Setup

```bash
pip install -r requirements.txt
```

## Verification 1: real GPT-2 weights load correctly

```bash
python3 -c "
from model import GPT
import torch, tiktoken

model = GPT.from_pretrained('gpt2')
print('params:', sum(p.numel() for p in model.parameters())/1e6, 'M')

enc = tiktoken.get_encoding('gpt2')
idx = torch.tensor([enc.encode('Hello, I am a language model,')])
torch.manual_seed(42)
out = model.generate(idx, max_new_tokens=30, top_k=50)
print(enc.decode(out[0].tolist()))
"
```

Actual output from this run:

```
params: 124.439808 M
Hello, I am a language model, I'm a problem solver in languages, so I'm trying to make a new language much like it's written here. I'm trying to create
```

124,439,808 parameters is the exact size of real GPT-2 (124M) — this
implementation is bit-compatible with OpenAI's actual released weights,
not just architecturally similar.

## Verification 2: the real data/training pipeline, end to end

```bash
# tokenize real FineWeb-Edu documents with the real GPT-2 BPE tokenizer
python3 data.py --target-tokens 6000000 --out-dir data/edufineweb

# train (defaults to a 6-layer/6-head/384-dim model; pass --n-layer 12
# --n-head 12 --n-embd 384 for the real 124M config, just much slower)
python3 train_gpt2.py --max-steps 300 --warmup-steps 30 --B 8 --T 256 \
    --total-batch-size 8192 --n-layer 6 --n-head 6 --n-embd 384
```

Actual run (6-layer/6-head/384-dim, ~19M params, 6M real FineWeb-Edu
tokens, Apple Silicon MPS, ~8 minutes for 300 steps):

| step | val loss |
| ---- | -------- |
| 0    | 10.8971  |
| 30   | 7.8581   |
| 60   | 7.3904   |
| 90   | 7.1701   |
| 120  | 7.0330   |
| 150  | 6.9514   |
| 180  | 6.8477   |
| 210  | 6.7983   |
| 240  | 6.7556   |
| 270  | 6.7263   |
| 299  | 6.7049   |

The starting loss, 10.8971, lands almost exactly on `ln(50304) = 10.83`
— the theoretically correct cross-entropy loss for a uniform random
prediction over the (padded) vocab size, and a strong sign the
implementation (loss computation, vocab padding, init) is correct before
any training happens at all. Loss then decreases monotonically under the
real warmup+cosine schedule.

Sample generation from this checkpoint (`"The history of science shows
that"`, temperature 0.9):

```text
The history of science shows that a most is much of their small years. A
year than a large years to understand a "The same system were more than
the following of the way of the "The most way of the most year
```

Not fluent — 300 steps on 6M tokens is nowhere near the original's ~19,000
steps on 10B tokens — but it's already picked up English-like local
structure (articles, quote pairing, plausible short phrases), which is the
right kind of output for this training budget. This validates the
pipeline is wired correctly; it is not a claim of GPT-2-quality output.

## Verification 3: HellaSwag eval

```bash
python3 hellaswag.py --model gpt2 --limit 300
```

Actual result, real GPT-2 (124M) weights, 300 examples from the real
HellaSwag validation set:

```
gpt2: 95/300 = 0.3167 accuracy (random baseline: 0.25)
```

The original build-nanogpt/nanoGPT reports real GPT-2 (124M) scores
~29.4% on the full 10,042-example validation set. 31.67% on a 300-example
subset is consistent with that (small subsets have higher variance) —
another confirmation that both the architecture and this eval's scoring
method (comparing average per-token loss across 4 candidate completions)
are implemented correctly.

## What's here

- `model.py` — the GPT-2 architecture: `CausalSelfAttention` (flash
  attention via `F.scaled_dot_product_attention`), `MLP`, `Block`, `GPT`
  (weight-tied embedding/head, GPT-2's residual-scaled init), plus
  `from_pretrained()` to load real OpenAI GPT-2 weights and
  `configure_optimizers()` implementing the decay/no-decay weight-decay
  split.
- `data.py` — tokenizes real documents streamed from
  `HuggingFaceFW/fineweb-edu` with real GPT-2 BPE (`tiktoken`) into uint16
  shards.
- `dataloader.py` — `DataLoaderLite`: reads shards sequentially, wraps
  across shards, supports DDP sharding by rank.
- `train_gpt2.py` — the training loop: linear warmup + cosine decay LR,
  gradient accumulation to a target token batch size, global-norm
  gradient clipping, fused AdamW when available, DDP-ready (untested,
  see DESIGN.md).
- `hellaswag.py` — the real HellaSwag commonsense-reasoning eval.

## Design

See [DESIGN.md](DESIGN.md) for what's faithfully reproduced vs.
intentionally scaled down for laptop feasibility, a real bug found while
testing (`datasets` streaming hanging for 8+ hours after an early
`break`, and the fix), and what was cut.
