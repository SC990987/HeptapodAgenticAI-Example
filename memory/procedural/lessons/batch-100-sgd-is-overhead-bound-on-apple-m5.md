---
type: lesson
id: batch-100-sgd-is-overhead-bound-on-apple-m5
title: Batch-100 SGD is overhead-bound on Apple M5
kind: implementation
status: supported
scope: [apple-silicon, mlp, small-batch]
evidence: ['run:calibrate/3ec2472cc5-s1', 'bench:synthetic step timing on this M5,
    MPS vs CPU, batch 100/1024/4096 (2026-12-09)']
sources: []
created: '2026-12-09'
updated: '2026-12-09'
---

## Lesson
On an Apple M5, SGD at batch 100 on a ~280k-parameter MLP is limited by per-step overhead, not arithmetic:
MPS reaches ~190-200k samples/s, barely more than the CPU. Budget **50 s per 10M-row epoch** for the batch-100
paper protocol, and use batch >= 1024 (~1.2M samples/s on MPS, about 6x) whenever the protocol leaves the
batch size free.

## When it applies (and when it does not)
- Applies: small MLPs (up to ~1M parameters) at small batches (up to ~256) on Apple-silicon MPS.
- A larger batch is not a free speed-up: it changes the optimization (number of updates, learning rate,
  generalization), so a batch change is an experiment with its own learning-rate tuning.
- Faithful reproductions that fix batch 100 (`configs/baldi2014/*`) must accept the cost.
- Larger work per step is compute-bound and favours MPS: 6x512 SiLU with AdamW at batch 4096 runs at 331k
  samples/s on MPS vs 130k on the CPU. CUDA GPUs are unmeasured.

## Evidence
- run:calibrate/3ec2472cc5-s1: paper protocol (4x300 tanh, SGD with momentum, batch 100, 10M training rows)
  on MPS, 201,311 samples/s; consecutive epochs, validation on 500k rows included, took 50.0 and 49.9 s.
- Synthetic step timing, 2026-12-09 (random 200k x 28 data on the device, 300 timed steps after 30 warm-up):

  | device | batch | network | optimizer | ms/step | samples/s |
  |---|---|---|---|---|---|
  | CPU | 100 | 4x300 tanh | SGD | 0.577 | 173k |
  | MPS | 100 | 4x300 tanh | SGD | 0.529 | 189k |
  | CPU | 1024 | 4x300 tanh | SGD | 2.394 | 428k |
  | MPS | 1024 | 4x300 tanh | SGD | 0.855 | 1,197k |
  | CPU | 4096 | 6x512 SiLU | AdamW | 31.6 | 130k |
  | MPS | 4096 | 6x512 SiLU | AdamW | 12.4 | 331k |

  On MPS a 10x larger batch costs only 1.6x more time per step: the signature of a fixed per-step cost.

## How to apply
- Estimate a queue before writing it: hours = epochs x (n_train / samples_per_s + eval seconds) / 3600; for
  the paper protocol 200 epochs x 50 s = 2.8 h per seed.
- Screen ideas at batch >= 1024 with a retuned learning rate (`configs/modern/mlp_adamw.yaml`).
- Keep host synchronizations rare: `runtime.log_every_steps: 2000`, the loss accumulated on the device, no
  `.item()` per step (`src/higgs/train.py`, `_train`).
