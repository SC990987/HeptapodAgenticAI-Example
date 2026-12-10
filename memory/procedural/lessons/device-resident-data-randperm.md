---
type: lesson
id: device-resident-data-randperm
title: Keep the training split on the device and index it with a per-epoch randperm
kind: implementation
status: supported
scope: [tabular, pytorch, large-n]
evidence: ['run:smoke/6a019940f9-s1', 'test:tests/test_train_evaluate.py::test_resume_is_bit_identical',
  'run:calibrate/3ec2472cc5-s1']
sources: []
created: '2026-12-09'
updated: '2026-12-09'
---

## Lesson
When the training split fits in device memory, move it to the device once and form each minibatch by indexing
it with a per-epoch `torch.randperm` drawn from a CPU generator seeded with (seed, epoch). This removes
DataLoader overhead and makes the batch order a pure function of (seed, epoch, batch index), so a checkpoint
needs only `epoch` and `batch` to resume bit-identically in the middle of an epoch.

## When it applies (and when it does not)
- Applies: tabular or pre-featurized data that fits with headroom. HIGGS training split: 10M x 28 float32 =
  1.12 GB plus 10 MB of labels, about 7% of a 16 GB M5's unified memory.
- Does not apply to data larger than device memory or to per-sample decoding or augmentation; use a DataLoader
  with a seeded sampler and checkpoint the sampler position instead.
- Draw the permutation with a CPU `torch.Generator`, so the order does not depend on the device, then move it:
  10M int64 indices are 80 MB per epoch, negligible next to a 50 s epoch.

## Evidence
- test:tests/test_train_evaluate.py::test_resume_is_bit_identical: a run stopped inside its first epoch
  (`+runtime.max_hours=1e-12`) and resumed ends with weights and validation AUCs identical to an uninterrupted
  run.
- run:smoke/6a019940f9-s1: end to end on MPS (50k rows).
- run:calibrate/3ec2472cc5-s1: 201k samples/s at batch 100 on 10M rows, slightly above the 189k/s of the
  synthetic benchmark that indexes random on-device data (lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`):
  the input pipeline adds no measurable cost.

## How to apply
`src/higgs/train.py`, `_train`:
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
