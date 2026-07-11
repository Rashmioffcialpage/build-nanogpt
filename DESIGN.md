# Design Doc: build-nanogpt

## Goal

Reproduce the actual GPT-2 architecture and the actual training recipe
from `karpathy/build-nanogpt` -- not a toy approximation -- and verify
correctness by means that don't require a multi-GPU cloud box: loading
real OpenAI GPT-2 weights into this implementation, and running the real
data/training/eval pipeline end-to-end at a scale a laptop can finish in
minutes.

## What's real here, and what's scaled down

**Real, unmodified:**
- The GPT-2 architecture (`model.py`): same layer structure, same weight
  tying, same residual-scaled init, same `flash attention` via
  `F.scaled_dot_product_attention`. Verified by loading actual GPT-2 (124M)
  weights via `from_pretrained("gpt2")` and confirming the parameter count
  matches exactly (124,439,808) and the model generates coherent text --
  see [README](README.md#verification-1-real-gpt-2-weights-load-correctly).
- The tokenizer: real GPT-2 BPE via `tiktoken`, not a custom/simplified one.
- The dataset: real documents streamed live from `HuggingFaceFW/fineweb-edu`
  (`sample-10BT` config), the same dataset+config the original trains on.
- The training recipe (`train_gpt2.py`): linear warmup + cosine decay LR,
  weight-decay split between matrix and non-matrix params, global-norm
  gradient clipping at 1.0, gradient accumulation to hit a target token
  batch size independent of micro-batch size, fused AdamW when available.
- The eval (`hellaswag.py`): real HellaSwag validation set, real
  4-way-completion-likelihood scoring method.

**Scaled down, intentionally, for laptop feasibility:**
- **Dataset size**: `data.py --target-tokens` defaults to 10M tokens vs.
  the original's 10B (1000x smaller). Downloading/tokenizing 10B tokens
  and training on them is a multi-hour, multi-GPU job; 10M tokens
  tokenizes in under a minute and is enough to verify the pipeline works
  and loss decreases correctly.
- **Model size**: default training config is 6 layers / 6 heads / 384 dim
  (~19M non-embedding params) rather than the real 124M config (12/12/768).
  `train_gpt2.py --n-layer 12 --n-head 12 --n-embd 384` (etc.) will run the
  real-size model; it's just slow on CPU/MPS.
- **Step count**: verified runs here are in the hundreds of steps, not the
  ~19,000 steps (10B tokens / 0.5M token batch) the original uses to
  actually reach GPT-2-quality loss.

The original README says reproducing real GPT-2 (124M) is "~1hr and ~$10"
on a cloud GPU box. Nothing here claims to have replicated that -- the
claim is narrower and verifiable: the architecture is bit-compatible with
real GPT-2, and the full training/data/eval pipeline runs correctly
end-to-end, just at a laptop-appropriate scale.

## A real bug found while testing: streaming dataset hangs on exit

`data.py` originally just tokenized documents from the streaming
`datasets` iterator and `break`-ed once the target token count was
reached. Running it for real showed the shards were written correctly to
disk within seconds (~7s of actual CPU time) -- but the process then sat
idle for **over 8 hours** doing nothing, never exiting.

This is a known rough edge in the HuggingFace `datasets` library: breaking
out of a streaming parquet iterator early can hang during generator/session
teardown (`fsspec`'s HTTP session doesn't clean up promptly). All the real
work — tokenizing, writing shards — was already done and flushed to disk;
the hang was purely in Python's normal interpreter cleanup afterward.

**Fix**: call `os._exit(0)` immediately after the final print, skipping
Python's normal cleanup entirely. Verified: reran with a smaller target
and it now exits in ~9 seconds instead of hanging indefinitely.

## DDP: present, not tested

`train_gpt2.py` includes the same DDP (multi-GPU) code path as the
original, gated behind the `RANK`/`WORLD_SIZE`/`LOCAL_RANK` env vars that
`torchrun` sets. This machine has one device (Apple Silicon MPS), so the
DDP path has never actually executed -- it's included for fidelity to the
original and because the single-process code path is unaffected by its
presence, but it should be treated as unverified until run on real
multi-GPU hardware.

## What was cut

- **No mixed-precision (`torch.autocast`) path.** The original uses
  `bfloat16` autocast on CUDA; MPS's bfloat16 support was inconsistent
  enough at implementation time that it was left out rather than shipping
  something untested. `torch.set_float32_matmul_precision("high")` is kept
  since it's harmless on all backends.
- **No `torch.compile`.** The original uses it for a real speedup on CUDA;
  it doesn't reliably help (and sometimes hurts) on MPS/CPU, and adds
  startup-time compilation cost that isn't worth it at laptop scale.
- **No resume-from-checkpoint logic** in the training loop -- checkpoints
  save at the end of a run but there's no `--resume` flag to continue from
  one. The original doesn't have full resume-from-mid-training either
  (per its own repo notes).
