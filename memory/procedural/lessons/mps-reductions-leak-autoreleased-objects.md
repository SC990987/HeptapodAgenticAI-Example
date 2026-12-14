---
type: lesson
id: mps-reductions-leak-autoreleased-objects
title: PyTorch MPS reductions leak autoreleased Objective-C arrays on the Python main
  thread
kind: troubleshooting
status: supported
scope: [pytorch-2.11, apple-mps, long-runs, small-batch]
evidence: ['run:baldi2014-dn6-all-published/0e71ceec0f-s1', 'script:analysis/leak_probe.py']
sources: []
created: '2026-12-13'
updated: '2026-12-14'
---

## Lesson
In a long PyTorch training loop on Apple MPS, push an Objective-C autorelease pool around the loop and drain it at
every log interval and epoch end. With torch 2.11.0 the MPS reductions tested (`sum`, `mean`, a sum over one
dimension, and the mean inside `binary_cross_entropy_with_logits`) leak 328-385 bytes per call: each `sum()`
autoreleases five `NSMutableArray` and one `NSArray` (10 malloc blocks, 384 bytes) outside any pool, and a Python
main thread never drains one. One loss per step leaks about 370 bytes per step for the life of the process. Tensor values are not touched; draining leaves training bit-identical.

Symptom: process memory (`footprint`, category MALLOC_SMALL) grows in proportion to training steps while
throughput stays flat; `leaks` reports nothing, because the pool still references the objects; swap grows.

## When it applies (and when it does not)
- Measured with torch 2.11.0, Python 3.14.3, macOS 26.5.2, Apple M5, MPS. Other torch versions are untested;
  CPU and CUDA have no Objective-C runtime and are unaffected.
- It matters for runs with many small steps. Origin: the 6-layer DN at batch 100 (100,000 steps per epoch, about
  87M steps per seed under the 2014 stopping rule) leaks about 37 MB per epoch, about 30 GB per seed. A batch-1024
  AdamW run leaks about 270 bytes per step but takes 10 times fewer steps per sample, about 100 MB per 40-epoch
  run, which is why q006 never showed it.
- Every extra reduction per step adds 10 blocks: an L2 penalty summed over 6 weight matrices inside the loss
  raised the leak to 2,678 bytes per step (`l2_in_loss` variant). Our SGD path applies L2 as weight decay instead.
- Results are unaffected. E001 and E003 ran the same step with the same torch (`git diff f19504a HEAD -- src/`
  is empty; their run metadata record torch 2.11.0, macOS 26.5.2), so each E003 continuation (64-69M steps in one
  process) should have held 23-26 GB of these objects; this is inferred from the per-step rate, not measured, and
  their throughput showed no time trend.
- `torch.mps.empty_cache()` does not help (407 bytes per step with it): it frees cached Metal buffers, not
  autoreleased objects.

## Evidence
- run:baldi2014-dn6-all-published/0e71ceec0f-s1 (q007, E004 seed 1), read with `footprint`: at epoch 150
  (2026-12-13 16:40 CST), while the run shared the GPU with q006 at about 40k samples/s, MALLOC_SMALL was 5.4 GB
  and grew 4 MB in 30 s (about 330 bytes per step); at epoch 380 (23:00 CST), training alone at 167k samples/s
  (97% of its solo calibration), it was 13 GB of a 16 GB footprint, with 8.3 of 9.2 GB of swap in use.
- script:analysis/leak_probe.py (2026-12-13; its header records every result): malloc bytes in use per step,
  37 variants, each in a fresh process on MPS. The full dn6 step leaks 361-373 bytes per step (9.9-10.0 blocks);
  switching off in turn the EMA updates, weight decay, momentum, the loss accumulator, the `X[idx]` gather or the
  per-step learning-rate assignment leaves 369-373. Single operations: `sum()` and `mean()` 385 bytes per call
  (10 blocks), the BCE-with-logits loss 369, `nn.Linear`'s forward 15 (it goes through `_mps_linear`). Heap
  snapshots over 3,000 `sum()` calls: +15,000 `NSMutableArray` (48 bytes), +12,000 array storage (16 bytes),
  +3,000 `NSArray` (32 bytes), +36 autorelease pool pages, 384 bytes per call. Draining a pool at each log
  interval: 0.0 and 0.5 bytes per step (two runs).
- Bit-identity on MPS (same script, `--identity`): 7,000 steps of the dn6 step with epoch boundaries and 437 EMA
  updates, run twice unchanged and once each with a pool drained per log interval and per step: all 370,201
  parameters, the 12 momentum buffers and the EMA states identical. End to end, the patched and the original
  `src/higgs/train.py` trained the dn6 architecture (SGD, momentum, EMA windows 1 and 5) for 2,000 steps
  (5 epochs) in a scratch project on synthetic data: same run id, `last.pt`, `best.pt` and EMA checkpoints
  identical bit for bit, identical evaluation files and logged records.
- The exact PyTorch source line was not identified: malloc stack logging aborts this Python build at
  `import numpy`.

## How to apply
A helper that calls `objc_autoreleasePoolPush` and `objc_autoreleasePoolPop` from `/usr/lib/libobjc.A.dylib`
through `ctypes`, with `restype = c_void_p` for the push and `argtypes = [c_void_p]` for the pop (a no-op off
macOS); enter it around the epoch loop, and pop then push again (`drain()`) inside the log-interval branch and
after each epoch's checkpoint. In this project since 2026-12-14 (branch `i002-screen-leak-fix`): `src/higgs/train.py`
(`AutoreleasePool`) with `tests/test_autorelease.py`: a CPU test that the loop drains once per log interval and per epoch end, a macOS
test that a drain releases autoreleased objects, and an MPS test that sees the leak itself.
