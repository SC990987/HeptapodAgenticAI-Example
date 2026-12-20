---
type: experiment
id: E049-capacity-of-the-object-transformer-at-10
title: 'Capacity of the object transformer at 10M rows: ParT''s width or ParT''s depth
  on E041''s recipe'
status: queued
result: pending
hypothesis: 'E041''s object transformer (width 64, 4 blocks, 206,597 parameters) is
  limited by its capacity at the 10M training rows: with E041''s recipe otherwise
  unchanged (lr 2e-3, 40 epochs, kept 1-epoch EMA), ParT''s width (128, 8 heads; 801,929
  parameters) or ParT''s depth (8 blocks; 406,533 parameters) raises seed 1''s kept
  EMA-1 val AUC above E041''s three-seed mean 0.908984 by at least 0.0006; predicted
  +0.0005 to +0.0030 for the width and +0.0003 to +0.0020 for the depth'
stage: screening
baseline: E041-object-transformer-with-part-pair-featur
runs: []
queue: queue/q020-e049-capacity-e050-seeds.yaml
sources: ['arxiv:2202.03772', E041-object-transformer-with-part-pair-featur, E047-validation-auc-against-the-number-of-tra,
  E045-final-ensemble-q018-s-transformer-seeds, E031-five-seed-validation-ensemble-of-e028-a]
tags: [objformer, capacity, width, depth, scaling, transformer, objective-3]
date: '2026-12-20'
---

## Hypothesis and prediction
Written 2026-12-20 between about 07:53 and 08:00 CST (the benchmarks below ended at about 07:53; the file's last edit
before the queue was set up, 07:59-08:00), before any config, code or run of this record (the configs were created at
08:06), while q007's seed 5 trained. The times first written here (08:40-09:30) ran ahead of the clock and were
corrected at 08:43, before any commit.

E041 carries the current final model (E045: the mean of its three seeds, test AUC 0.911091) and is small: width 64,
four pre-norm blocks, four heads of 16, 206,597 parameters. Two observations point to its size as a limit at HIGGS's 10M
training rows, and one points the other way:
- E047 measured E034's transformer (the same network without the pair biases) at 1.25M-10M rows: its gains per doubling
  of rows shrink (+0.00716, +0.00463, +0.00354), and its fit levels off at 0.914 (0.911 to 0.921) at its fixed size,
  while the 5x512 MLP (about 1.07M parameters) shows no floor. A level that the curve approaches at fixed size is what a
  capacity limit predicts; the recipe can also produce one (E047, Analysis and Follow-ups, where this test was proposed;
  the floor rests on one transformer seed per size below 10M).
- ParT, whose pair features E041 uses, has as its baseline a particle embedding of dimension d = 128, 8 particle
  attention blocks and 2 class attention blocks, with 8 heads (inferred from the 8 output channels of its pair encoder)
  and 2.14M parameters, a size its authors call "a reasonable baseline but is not extensively optimized"
  (arxiv:2202.03772, l.310-311, Table `tab:cost`, l.425-446).
- Against: E041 already fits its training rows better than the validation rows. At fixed weights its val BCE exceeds
  its training BCE by 0.0093 at the kept EMA-1 and 0.0157 at the final weights, and its live val BCE turns up after
  epoch 36 (E041, Analysis; lesson `on-higgs-a-small-transformer-over-the-six-reconstructed-obje`). A larger network
  will fit the training rows more; the kept EMA-1 is read at its best epoch, so whether that costs AUC is open.

Each arm moves one of E041's two size dimensions to ParT's value and changes nothing else: width 128 with 8 heads (head
width 16, as in E041; the pair network then gives 8 biases per pair), or 8 blocks at width 64. Which dimension helps,
if either, decides the next size to try.

Prediction: width +0.0005 to +0.0030, depth +0.0003 to +0.0020, over 0.908984. A gain near 0 would not surprise: the
recipe was tuned at width 64 (the rate by E034's check), and the extra parameters may go into fitting the training rows.

Rule. Metric: the kept 1-epoch EMA's val AUC on all 500,000 validation rows, summary.json `ema.best.ema1.auc` (MPS, at
training), as in E034 and E041. Before the rule is read, each run passes three checks: a CPU readout of
`checkpoints/ema1_best.pt` (`python -m higgs.evaluate <run> --split val --checkpoint ema1_best --device cpu`) agrees with
summary.json within 1e-6; the epoch stored in `ema1_best.pt` equals summary.json `ema.best.ema1.epoch`; and the run's
`checkpoints/` folder holds no iCloud copy (a file named `<name> <n>.pt`; I009). A run that fails a check is resolved
before its number is used. Comparator: E041's seeds 1-3 at their kept EMA-1, 0.909184, 0.908943 and 0.908825 (mean
0.908984, SD 0.000183; E041, Results).
1. Stage 1 (queue q020: seed 1 of each arm, 40 epochs). Gain1 = the arm's kept EMA-1 val AUC minus 0.908984.
   - Gain1 >= +0.0006: lead, and the arm goes to stage 2. The threshold is about three standard errors of one seed
     against a three-seed mean at E041's seed SD (0.000183 x sqrt(1 + 1/3) = 0.000211). It is also close to the gain
     at which the arm's three-seed ensemble would match E041's ensemble at equal training time under rule 3's fit,
     estimated from E041's one- and three-seed values (A 0.911915, B 0.002931) and today's cost estimates, with the
     arm's ensemble assumed to gain as much over its members as E041's (+0.001954): about +0.00055 for the width (c
     2.3, 3c about 7 E041 seeds) and +0.00046 for the depth (c 1.9).
   - Gain1 <= 0: refuted for that arm, at lr 2e-3 as specified.
   - Otherwise inconclusive, and the arm stops: a gain this small would not repay its cost under rule 3.
   - A run that diverges (exit code 2) or fails, or whose kept EMA-1 reads below 0.9, is reported and counts as not
     supported at lr 2e-3; the next step is then a 10-epoch rate check at 1e-3, not stage 2.
   - If both arms lead, both go to stage 2, the width first. The dimension that leads is the one to scale next; if both
     lead, the combined size (width 128 and 8 blocks, ParT's, about 4.3 times E041's step time) comes next.
2. Stage 2 (a later queue: seeds 2 and 3 of a leading arm, same configs). Gain2 = the arm's three-seed mean minus the
   mean of E041's seeds 1-5 (E050 adds seeds 4 and 5 in q020; seeds 1-3 if those do not finish). Supported if Gain2 >
   0.0003 and more than twice its Welch standard error (from the arm's three seeds and E041's seeds); refuted if Gain2
   <= 0; inconclusive otherwise.
3. Adoption, at equal training time (after stage 2, for a supported arm). c = the arm's mean session seconds per seed
   (summary.json) divided by E041's mean over its seeds (7,388.4 s over seeds 1-3; over seeds 1-5 once E050's exist).
   The arm's three-seed ensemble (the mean probability of its three kept EMA-1 networks) is compared with E041's
   ensemble of 3c seeds, read from E041's k-seed ensembles (k = 1-5; each the mean val AUC over all k-subsets of seeds
   1-5, the mean probability at `ema1_best`) through the least-squares fit AUC(k) = A - B/k (the variance term of an
   average of k exchangeable members), evaluated at k = 3c. Above it: the arm's family replaces E041's as the transformer
   family of the next final model's candidates and gets the next seeds. Below it: the capacity result stands, further
   GPU hours go to E041 seeds, and the arm's trained seeds may still enter a final model's candidate list. Reported
   beside it, information only: the 2026-12-17 form of the bar (the arm's mean single network against E041's c-seed
   ensemble), which suits a final model of one network; the final model has been an ensemble since E045. This bar
   replaces the decision log's E028-based bar for a resized E041, a network of the same architecture.
4. Reported, no decision attached: seconds per epoch, c, parameters, multiply-adds per event, CPU time to score the
   500,000 validation rows; the epoch of the kept EMA-1 and of the live val BCE minimum; the fixed-weight gap (val BCE
   minus training BCE on 500,000 training rows in evaluation mode, as `analysis/q018_fit_gap.py` measures it) at the
   kept EMA-1 and at the final weights, against E041's 0.0093 and 0.0157.

No test evaluation in this record. Its networks reach the test split only through a final model's registration.

Amendment, 2026-12-20 08:43 CST, before any run (from the ml-engineer's reading of the rule while writing
`analysis/q020_readout.py`): "E041's seeds 1-5 once E050's exist" means once both of E050's seeds pass the checks
above; otherwise seeds 1-3 serve rule 2's comparator, c and rule 3's fit. A run's seconds are its summary.json
`session_seconds`, or its `active_seconds` if it was resumed (`session_seconds` then holds only the last session;
E041's seeds 1-3 were never resumed, and their active seconds exceed their session seconds by 1.6-1.7 s). Seconds per
epoch are the median gap between validation records. The checks also run on E041's seeds 1-3, whose files enter T and
T5; a failure there stops the readout. The readout also compares the epoch stored in `last.pt` with summary.json
beside rule 4's fixed-weight gap, information only.

## Setup
- Configs (written by the ml-engineer from this record): `configs/modern/e049_objformer_w128.yaml` (experiment
  `e049-objformer-w128`: `model.width: 128`, `model.heads: 8`) and `configs/modern/e049_objformer_d8.yaml` (experiment
  `e049-objformer-d8`: `model.depth: 8`), each extending `configs/modern/e041_objformer_pairs.yaml`, with nothing else
  changed: ParT's pair biases (pointwise network 4 -> 64 -> 64 -> heads), lr 2e-3, AdamW with weight decay 2e-2 on every
  linear weight, batch 1024, one warm-up epoch then cosine over 40 epochs, the 1- and 5-epoch weight EMAs read at every
  epoch and kept at their best val AUC. `tests/test_configs.py` pins these differences. Like E041, the networks compute
  physics quantities from the inputs (TASK.md); reports say so.
- The rate is not re-tuned, so that the size is the only change. E034's three-point check at width 64 found a flat top
  (kept EMA-1 val AUC 0.901138 at 1e-3, 0.902552 at 2e-3, 0.902649 at 4e-3; E034, Results). A wider or deeper network
  may prefer another rate, so an arm refuted or inconclusive here is so at 2e-3 only.
- Seeds: 1 in stage 1; 2 and 3 in stage 2 if an arm leads.
- Cost (2026-12-20, `analysis/e049_size_benchmark.py`, output in `reports/E049-capacity-of-the-object-transformer-at-10/
  tables/`): milliseconds per training step on MPS (batch 1024 of real training rows, forward, backward and AdamW; three
  interleaved rounds of 50 steps, median), measured while q007's seed 5 trained: E041's size 19.21; width 128 with 8
  heads 44.31 (2.31 times); 8 blocks 36.25 (1.89 times); for reference width 96 with 6 blocks 45.70 (2.38) and width
  128 with 8 blocks 83.01 (4.32). Scaled from E041's 7,184-7,752 s per seed: about 4.6-5.0 h for the width arm and
  3.8-4.1 h for the depth arm, alone on the GPU. Each run's first epochs give its own time per epoch. Sharing the GPU
  does not pay at these sizes (`analysis/e049_concurrency_benchmark.py`, 25 s per measurement, same conditions): two
  E041-sized runs at once gave 1.17 times the throughput of one, two width-128 runs 1.05 times, a width-128 and a
  depth-8 run 1.02 times; the queue runs one at a time.
- Queue q020, entries 0 (width) and 1 (depth), then E050's two E041 seeds. Readout: `analysis/q020_readout.py`,
  written and checked on fake numbers before any q020 run.

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups
- Stage 2 for a leading arm (seeds 2 and 3), queued after stage 1 is read.
- If neither arm leads: capacity is not E041's limit at lr 2e-3 under this recipe; the remaining levers are the rate
  for the larger size (a 10-epoch check at 1e-3), the schedule (E041 over 60 epochs, agenda Next up 1d) and E046's
  lepton frame.
- The next final model's registration lists its candidates: T, T over E033's eight copies, the five-seed T of E050 and
  its eight-copy mean, and the ensemble of any arm adopted under rule 3.
