---
type: lesson
id: batch-100-sgd-is-overhead-bound-on-apple-m5
title: Batch-100 SGD is overhead-bound on Apple M5
kind: implementation
status: supported
scope: [apple-silicon, mlp, small-batch]
evidence:
- run:calibrate/3ec2472cc5-s1
- bench:synthetic step timing on this M5, MPS vs CPU, batch 100/1024/4096 (2026-12-09)
- E002-train-the-paper-protocol-dn-to-the-publi
- run:baldi2014-dn-all-published/21642f2c1e-s1
- run:baldi2014-dn-all-published/21642f2c1e-s2
- E003-final-model-paper-protocol-dn-trained-to
- run:baldi2014-dn-all-200/e5ba492053-s3
- run:baldi2014-dn-all-published/21642f2c1e-s3
- run:baldi2014-dn-all-200/e5ba492053-s4
- run:baldi2014-dn-all-published/21642f2c1e-s4
- run:baldi2014-dn-all-200/e5ba492053-s5
- run:baldi2014-dn-all-published/21642f2c1e-s5
- run:calibrate/54f7d543d1-s1
- run:calibrate/1a609792d6-s1
- bench:analysis/bench_contention.py, batch 100 beside batch 1024 (2026-12-13)
- run:calibrate/a3afab5705-s1
- run:calibrate/fd66f6dfbd-s1
- run:calibrate/7c633cfe84-s1
- run:baldi2014-dn6-all-published/0e71ceec0f-s1
- E006-modern-mlp-baseline-5x512-silu-adamw-cos
- E007-learning-rate-1e-3-and-4e-3-against-2e-3
- E008-depth-8-hidden-layers-of-512-against-5-m
- E009-training-length-120-epochs-against-40-co
- E010-width-5x1024-against-5x512-both-at-learn
- bench:analysis/q006_curves.py section 5, q006 (batch 1024) beside q007 (batch 100)
  over 10.9 h (2026-12-13)
- E004-6-layer-dn-5-hidden-layers-of-300-under
- run:baldi2014-dn6-all-published/0e71ceec0f-s2
- run:baldi2014-dn6-all-published/0e71ceec0f-s3
- run:baldi2014-dn6-all-published/0e71ceec0f-s4
- run:baldi2014-dn6-all-published/0e71ceec0f-s5
sources: []
created: '2026-12-09'
updated: '2026-12-21'
---

## Lesson
On an Apple M5, SGD at batch 100 on a ~280k-parameter MLP is limited by per-step overhead, not arithmetic:
MPS reaches ~190-200k samples/s, barely more than the CPU. Budget **50 s per 10M-row epoch** for the batch-100
paper protocol (**60-62 s** for its 6-layer DN, 5x300; E004), and use batch >= 1024 whenever the protocol leaves the batch size free: the same network and
optimizer at batch 1024 trained at 1.14M samples/s in a real one-epoch run, 5.7x (5.5x per 10M-row epoch with
validation, 9.1 s against 50.3 s; a synthetic benchmark gave about 6x). Two such runs in parallel on one MPS GPU raise the aggregate rate by **1.31-1.40x sustained** (72-77 s
per epoch each, over three parallel pairs in E002 and E003), not the 1.85x a 41 s benchmark showed: plan parallel queues on the sustained figure.

## When it applies (and when it does not)
- Applies: small MLPs (up to ~1M parameters) at small batches (up to ~256) on Apple-silicon MPS.
- A larger batch is not a free speed-up: it changes the optimization (number of updates, learning rate,
  generalization), so a batch change is an experiment with its own learning-rate tuning.
- Faithful reproductions that fix batch 100 (`configs/baldi2014/*`) must accept the cost.
- Larger work per step is compute-bound and favours MPS: 6x512 SiLU with AdamW at batch 4096 runs at 331k
  samples/s on MPS vs 130k on the CPU. CUDA GPUs are unmeasured.
- From width 512 up, batch 1024 is compute-bound: in real one-epoch runs with AdamW, 5x512 trained at 359k
  samples/s, 8x512 at 208k and 5x1024 at 93k, about inversely to the parameter count (1.07M, 1.85M, 4.23M), and
  batch 4096 gained only 11-17% in a synthetic timing. Budget these networks by parameters x samples, not steps.
- A batch-100 run and a batch-1024 run sharing the GPU do about one solo run's work between them: no gain over
  running them one after the other. Measured over 10.9 h (q006 beside q007, 2026-12-13, 09:00-19:51 CST): every
  q006 run (batch 1024, AdamW; 5x512, 8x512, 5x1024) trained at 63-71% of its solo one-epoch calibration, and
  q007's seed 1 (batch 100, 5x300 tanh) at 24-40% of its solo 172k samples/s by hour (31% over the overlap), about
  0.69 + 0.31 = 1.0 solo runs together (median `samples_per_s` of the 2000-step records; Evidence). Alone after
  q006 finished, the batch-100 run returned to 167k (97% of solo) at once. The 60 s synthetic timing
  (`analysis/bench_contention.py`: 56% and 83%, about 1.39x) overstated the shared throughput by about 40%. The logs
  do not separate GPU contention from the thermal limits of the fanless machine (thermal pressure "heavy" at 16:40,
  agenda of 2026-12-13) or from q007's growing host memory (5.4 GB of leaked objects at 16:40 and swap at 8.3 GB
  later; lesson `mps-reductions-leak-autoreleased-objects`). The figure rests on one 10.9 h overlap of one pair of
  queues, and the batch-1024 ratios are against one-epoch calibrations, not a sustained solo run, so their 0.69 may
  understate. Either way, run a batch-100 queue and a batch-1024 queue one after the other.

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
- Two processes in parallel, E002 (q004; run:baldi2014-dn-all-published/21642f2c1e-s1 and -s2, paper protocol
  with weight EMAs, 2026-12-10/11; `analysis/e002_curves.py`, from the `metrics.jsonl` timestamps):
  - 693 and 685 epochs in 13.89 and 13.77 h: 72.1 and 72.3 s per epoch, 138.6k and 138.2k samples/s per run with
    evaluations, 140.0k and 140.1k training only (time-weighted over the 2000-step log records).
  - Aggregate 276.4k samples/s = 1.37x E001's single-process 201.9k (run:baldi2014-dn-all-200/e5ba492053-s1
    and -s2, wall clock with evaluations). The registration's 41 s benchmark measured 186.5k each, 373k = 1.85x.
  - Per process: 174k over the first 2 min, then 135-146k in every hour of the 13.8 h overlap; seed 1 alone
    after seed 2 finished: 197k. The drop came within the first hour and did not recover while both ran; the
    logs do not say whether thermal or power limits or GPU contention caused it.
  - Against the two seeds one after the other (19.0 h at 49.6 s per epoch), the parallel run saved 5.1 h (27%).
- Two processes in parallel again, E003 (q005, 2026-12-11/12; seeds 3 and 4 in parallel, then seed 5 alone, the
  same code and protocol; `analysis/e003_curves.py`, section 7, wall clock per epoch with validation):
  - Epochs 1-200 (`dn_all_200`): 76.6 s per epoch for each of seeds 3 and 4 in parallel, against 50.1 s for seed 5
    alone, an aggregate of 1.31x.
  - Continuations to the 2014-rule stop: 73.3 and 74.2 s per epoch in parallel against 51.6 s alone, 1.40x.
  - Queue q005 took 35.5 h of wall clock, of which 5.0 h was an idle gap between seeds 3-4 and seed 5, so 30.5 h of
    training against the registered estimate of about 30 h.
  - `summary.samples_per_second` read 196.4k for seed 3 and 143.2k for seed 4, which ran side by side throughout:
    the field reflects only the last few epochs.

- Real one-epoch calibrations on the full data, 2026-12-13 (throughput in training only, then seconds per epoch
  with validation; `active_seconds` include a startup that is 15% of a one-epoch run, so they are not used):
  - run:calibrate/54f7d543d1-s1: the paper protocol with `train.batch_size=1024` (4x300 tanh, SGD), 1,138.6k
    samples/s, 9.14 s per epoch: 5.66x and 5.50x run:calibrate/3ec2472cc5-s1 (201.3k, 50.26 s for its first
    epoch).
  - run:calibrate/7c633cfe84-s1: `dn6_all_published` (5x300 tanh, batch 100, weight EMAs), 172.0k, 59.4 s.
  - run:calibrate/1a609792d6-s1 (5x512 SiLU, AdamW, batch 1024): 359.3k, 28.6 s;
    run:calibrate/a3afab5705-s1 (8x512): 207.5k, 49.6 s; run:calibrate/fd66f6dfbd-s1 (5x1024): 93.2k, 109.4 s.
  - The synthetic timings of the same networks (`analysis/bench_modern_throughput.py`) were within 6% of these.
- Contention, synthetic (`analysis/bench_contention.py`, 2026-12-13): 5x300 tanh SGD at batch 100, 174.5k samples/s
  alone and 98.1k beside a 5x512 AdamW process at batch 1024, which ran at 350.9k alone and 290.1k beside it.
- Contention, measured over hours (`analysis/q006_curves.py`, section 5; q006 and q007 started together at 09:00 CST
  on 2026-12-13 in two terminals, q006's last run finished at 19:51 CST). Median `samples_per_s` of each run's
  2000-step records against the median of its network's solo one-epoch calibration (run:calibrate/1a609792d6-s1
  360.9k for 5x512, run:calibrate/a3afab5705-s1 207.9k for 8x512, run:calibrate/fd66f6dfbd-s1 93.1k for 5x1024,
  run:calibrate/7c633cfe84-s1 172.4k for the 5x300 batch-100 network):
  - q006, batch 1024 (E006-E010): run:modern-mlp-adamw/2e42d05b76-s1 / -s2 257.4k / 248.3k (71% / 69%);
    run:modern-mlp-adamw-lr1e-3/f036f28c2c-s1 / -s2 240.7k / 240.8k (67% / 67%);
    run:modern-mlp-adamw-lr4e-3/b3b31322e2-s1 / -s2 249.6k / 250.0k (69% / 69%);
    run:modern-mlp-adamw-8x512/313046bbf4-s1 / -s2 148.0k / 144.7k (71% / 70%);
    run:modern-mlp-adamw-120ep/6f10c8bd25-s1 / -s2 240.6k / 228.1k (67% / 63%);
    run:modern-mlp-adamw-5x1024-lr1e-3/da618b206c-s1 / -s2 63.6k / 64.4k (68% / 69%). Seconds per epoch with
    validation 40.1-45.0 (5x512; 28.6 alone), 69.2-70.8 (8x512; 49.6), 157.9-160.0 (5x1024; 109.4). The queue took
    10.86 h against the 7.4 h planned alone from the calibrations (68%).
  - q007, batch 100 (run:baldi2014-dn6-all-published/0e71ceec0f-s1): hourly medians 58.9k, 55.9k, 62.5k, 68.7k and
    62.1k from 09:00 to 14:00 CST (34%, 32%, 36%, 40%, 36% of solo), then 46.9k, 43.4k, 41.0k, 40.9k and 41.2k
    from 14:00 to 19:00 CST (27%, 25%, 24%, 24%, 24%), while q006 ran its 120-epoch arm (from 13:21) and its 5x1024
    arm (from 16:19); 52.7k (31%) over the whole overlap:
    196 epochs in 10.85 h, a median 184.2 s per epoch. Alone after 19:51 CST (read to 23:45 CST; it kept training):
    165.6k-168.6k in each whole hour (96-98%; 166.8k over 3.9 h), a median 61.5 s per epoch.
  - Work done together: 0.69 (median of the twelve q006 ratios) + 0.31 (q007: 52.7k / 172.4k; by epochs,
    196 x 61.5 s / 10.85 h = 0.31) = 1.00 solo-run equivalents (`analysis/q006_curves.py`, section 5, q007's
    records read to `--until 2026-12-14T05:45:00Z`).
- Sustained, five full runs of the 6-layer DN (5x300 tanh, batch 100; E004, q007; `analysis/e004_curves.py`,
  section 7). Seconds per epoch come from the eval timestamps (validation, EMA readouts every 5 epochs and snapshots
  every 10 included); an epoch counts as alone when no other queue run was active (`runs/_queue/*.jsonl`).
  - Alone: medians 60.9 / 61.9 / 61.2 / 60.2 / 59.6 s per epoch over 706 / 799 / 780 / 802 / 848 epochs (seeds 1-5),
    in line with the one-epoch calibration's 59.4 s. Active time was 14.17-14.29 h per seed for stops at epochs
    783-849.
  - Seed 1's 196 epochs beside q006 took a median 184.1 s, and the whole run 23.11 h.
  - Against the 4x300 DN alone (49.4-51.4 s; E003's seed 5 51.4 s with the same EMA readouts), the 6-layer DN takes
    1.16-1.25 times the time for 1.32 times the weights (370,201 against 279,901). Inference: the time grows less
    than the arithmetic does, as it would under a per-step cost that grows with the number of layers (6 linear layers
    against 5). These timings cannot tell that apart from a step that is partly bound by arithmetic.

## How to apply
- Estimate a queue before writing it: hours = epochs x (n_train / samples_per_s + eval seconds) / 3600; for
  the paper protocol 200 epochs x 50 s = 2.8 h per seed; for the 6-layer DN (5x300) 60-62 s per epoch alone, 14.2-14.3
  h per seed under the 2014 rule (E004). Two seeds in parallel: 72-77 s per epoch each (1.31-1.40x the aggregate of one).
  A batch-100 queue beside a batch-1024 queue: plan on 1.0x (the batch-1024 runs at about 69% of solo, the batch-100
  run at about 31%), so run them one after the other.
- Benchmark parallel throughput for at least an hour before planning on it: a 41 s measurement gave 1.85x, 35%
  above the sustained 1.37x.
- Measure a run's throughput from the `metrics.jsonl` timestamps (samples over wall time).
  `summary.samples_per_second` and the `labmind report` progress line average only the last 200 log intervals
  (about 4 epochs): 199.7k for E002's seed 1, whose last epochs ran alone, against 138.6k over its run.
- Screen ideas at batch >= 1024 with a retuned learning rate (`configs/modern/mlp_adamw.yaml`).
- Keep host synchronizations rare: `runtime.log_every_steps: 2000`, the loss accumulated on the device, no
  `.item()` per step (`src/higgs/train.py`, `_train`).
