---
type: lesson
id: device-resident-data-randperm
title: Keep the training split on the device and index it with a per-epoch randperm
kind: implementation
status: validated
scope: [tabular, pytorch, data-fits-in-device-memory]
evidence: ['run:smoke/6a019940f9-s1', 'test:tests/test_train_evaluate.py::test_resume_is_bit_identical',
  'run:calibrate/3ec2472cc5-s1', 'run:baldi2014-dn-all-200/e5ba492053-s1', 'run:baldi2014-dn-all-200/e5ba492053-s2',
  'run:baldi2014-dn-all-200/e5ba492053-s5', 'run:smoke-e002-cut/01d522282d-s1', 'run:smoke-e002-cont/01d522282d-s1',
  'test:tests/test_continuation.py::test_resume_after_interrupt_with_ema_is_exact']
sources: []
created: '2026-12-09'
updated: '2026-12-12'
---

## Lesson
When the training split fits in device memory, move it to the device once and form each minibatch by indexing
it with a per-epoch `torch.randperm` drawn from a CPU generator seeded with (seed, epoch). The batch order is then
a pure function of (seed, epoch, batch index), so a checkpoint needs only `epoch` and `batch` to resume
bit-identically in the middle of an epoch. In the origin project the input pipeline added no measurable cost on top
of the training step. No DataLoader was measured, so the saving over one is unknown.

## When it applies (and when it does not)
- Applies: tabular or pre-featurized data that fits in device memory with headroom. Origin example: the HIGGS
  training split, 10M x 28 float32 = 1.12 GB plus 10 MB of labels, about 7% of a 16 GB M5's unified memory.
- Does not apply to data larger than device memory or to per-sample decoding or augmentation; use a DataLoader
  with a seeded sampler and checkpoint the sampler position instead.
- Draw the permutation with a CPU `torch.Generator`, so the order does not depend on the device, then move it:
  10M int64 indices are 80 MB per epoch, negligible next to a 50 s epoch.
- Verified on CPU with synthetic data and on Apple MPS (torch 2.11.0), one process on one device. Untested: CUDA,
  several processes or devices, and resuming across torch versions.
- Untested: randomness inside a training step. Every resume check ran with dropout 0, so the restore of the RNG
  states (`src/higgs/train.py:206`, captured at `:249`) has not been exercised where it matters.

## Evidence
- test:tests/test_train_evaluate.py::test_resume_is_bit_identical (CPU, synthetic data): a run stopped inside its
  first epoch (`+runtime.max_hours=1e-12`) and resumed ends with weights and validation AUCs identical to an
  uninterrupted run.
- test:tests/test_continuation.py::test_resume_after_interrupt_with_ema_is_exact (CPU, synthetic data): runs cut
  between weight-EMA updates, from scratch and in a continuation (`train.init_from`), and resumed end with the
  same weights, EMA state, EMA checkpoints and evaluation records as uninterrupted runs.
- Seeded determinism at full scale on MPS (`analysis/consolidation_checks.py`, section 3, 2026-12-12): E001's
  interrupted first attempt at seed 1 (archived; 22 epochs; commit 7102c7f, labmind 0.1.0) and the reported seed-1
  run (run:baldi2014-dn-all-200/e5ba492053-s1, a fresh start at commit b9f1fdf, labmind 0.2.0, the same
  `src/higgs` and config) agree exactly in all 22 validation records and all 1,114 train-loss records.
- Mid-epoch resume on MPS with HIGGS rows (same script, section 4): run:smoke-e002-cut/01d522282d-s1, interrupted
  100 steps into epoch 41 (50k training rows) and resumed, against run:smoke-e002-cont/01d522282d-s1 (the same
  config and seed, uninterrupted): identical validation records, model tensors, momentum buffers and weight-EMA
  state (1,119,604 values).
- Throughput (same script, section 6: samples over `active_seconds`, validation included): 201.5k, 202.1k and
  199.8k samples/s for the three 200-epoch runs that trained alone (run:baldi2014-dn-all-200/e5ba492053-s1, -s2
  and -s5) and 197.2k for the 3-epoch calibration run (run:calibrate/3ec2472cc5-s1, start-up included), against
  189k in the synthetic benchmark, which indexes random data held on the device the same way (lesson
  `batch-100-sgd-is-overhead-bound-on-apple-m5`). The input pipeline adds no measurable cost on top of the
  training step. (`samples_per_second` in the run records covers only the last few epochs.)
- run:smoke/6a019940f9-s1: end to end on MPS (50k rows).

## How to apply
Origin project code, `src/higgs/train.py`, `_train`:
```python
X, Y = to_device(x_np, device), to_device(y_np, device)        # once per session
...
gen = torch.Generator().manual_seed(seed * 1_000_003 + epoch)   # CPU generator
order = torch.randperm(n, generator=gen).to(device)
for b in range(state["batch"], steps_per_epoch):                # resumes mid-epoch
    idx = order[b * bs:(b + 1) * bs]
    logits = model(X[idx])
```
Checkpoint `epoch` and `batch` with the model, optimizer and RNG states, and drop the incomplete last batch
so `steps_per_epoch` is fixed.
