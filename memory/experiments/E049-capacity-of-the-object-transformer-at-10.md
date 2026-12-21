---
type: experiment
id: E049-capacity-of-the-object-transformer-at-10
title: 'Capacity of the object transformer at 10M rows: ParT''s width or ParT''s depth
  on E041''s recipe'
status: running
result: pending
hypothesis: 'E041''s object transformer (width 64, 4 blocks, 206,597 parameters) is
  limited by its capacity at the 10M training rows: with E041''s recipe otherwise
  unchanged (lr 2e-3, 40 epochs, kept 1-epoch EMA), ParT''s width (128, 8 heads; 801,929
  parameters) or ParT''s depth (8 blocks; 406,533 parameters) raises seed 1''s kept
  EMA-1 val AUC above E041''s three-seed mean 0.908984 by at least 0.0006; predicted
  +0.0005 to +0.0030 for the width and +0.0003 to +0.0020 for the depth'
stage: screening
baseline: E041-object-transformer-with-part-pair-featur
runs: [e049-objformer-w128/4f3d0b421f-s1, e049-objformer-d8/405d818676-s1]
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
### Stage 1 (queue q020; read 2026-12-21, 07:04-07:20 CST)
Queue q020 ran its four entries one at a time on MPS, alone on the GPU, from 2026-12-20 15:52 to 2026-12-21 04:11 CST
(status.json): the width arm 15:52-20:34 CST, the depth arm 20:34-00:17 CST, then E050's E041 seeds 4 and 5. All four
were launched from commit 41a988f with no change under `src/` (each run's `code.diff` holds only
`memory/experiments/runs.jsonl`) and completed 40 epochs (390,600 steps) without a resume (status.json `resumes` 0). The
arms' stop reason is `early_stopping` at epoch 40, E041's seeds' `max_epochs`: a label only (Analysis, item 4).

Pre-rule checks, all passed:
- I009: `analysis/i009_checkpoint_scan.py` over all 184 run folders (506 checkpoints), run by the lead at about 07:02 CST
  (`reports/I009-icloud-sync-leaves-stale-checkpoints-and/tables/checkpoint_scan.txt`): no stored-epoch mismatch and no
  iCloud copy in any q020 run or in E041's seeds; its three findings are the known ones in
  `e047-curve-mlp/aed01378f1-s1` and `e047-curve-objformer/b9c8264d39-s1`.
- CPU readouts, 2026-12-21 07:04:28-07:06:19 CST (`OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 .venv.nosync/bin/python
  -m higgs.evaluate <the four run ids> --split val --checkpoint ema1_best --device cpu`; `eval/val@ema1_best.json` in
  each run), minus summary.json: -3.3e-10 (width), +4.0e-10 (depth), +8.0e-11 and -2.0e-09 (E041 seeds 4 and 5); E041's
  seeds 1-3 from 2026-12-19: -1.5e-09, -9.8e-10, +6.7e-10. The epoch stored in each `ema1_best.pt` equals summary.json's
  (24 and 27; E041 30, 31, 30, 30, 30), `last.pt` stores epoch 40 in both arms, and no `checkpoints/` folder holds an
  iCloud copy (the readout's checks, all "ok").

Readout: `analysis/q020_readout.py`, unchanged since its self-test on fake numbers before q020, run 07:06:37-07:11:07
CST, exit 0; output `reports/E049-capacity-of-the-object-transformer-at-10/tables/q020_readout.txt` and `.json`. It
reproduced each recorded number it checks (E041's seeds 1-3 and their mean 0.908984, their mean session time 7,388.4 s,
T 0.910938, A 0.911915, B 0.002931).

Rule 1, stage 1 (Gain1 = the arm's kept EMA-1 val AUC minus 0.908984; lead at >= +0.0006):

| arm | run | kept EMA-1 val AUC, MPS (epoch) | CPU readout | Gain1 | outcome |
|---|---|---|---|---|---|
| width 128, 8 heads | `e049-objformer-w128/4f3d0b421f-s1` | 0.911100 (24) | 0.911100 | **+0.002116** | lead |
| 8 blocks | `e049-objformer-d8/405d818676-s1` | 0.910934 (27) | 0.910934 | **+0.001950** | lead |

The readout's verdict: "STAGE 1: stage 2 (seeds 2 and 3) for the width then the depth arms; the combined size (width 128
and 8 blocks, ParT's, about 4.3 times E041's step time) comes next".

Uncertainty, outside the rule (`tables/q020_diagnosis.txt`, section 0): at the rule's SE of one seed against E041's
three-seed mean (0.000211), Gain1 is 10.0 (width) and 9.2 (depth) SEs. Against E041's five seeds (mean 0.908999, SD
0.000156; E050) the arms read +0.002102 and +0.001936, each above every E041 seed. Paired DeLong on the 500,000
validation rows (row sampling only; one seed per arm measures no seed variance): width minus each E041 seed +0.001917 to
+0.002275 (SE 0.000113-0.000114, z 17.0-20.2), depth +0.001751 to +0.002109 (SE 0.000116, z 15.1-18.2); width minus depth
+0.000166 (SE 0.000110, z 1.5), so one seed each does not tell the two arms apart.

Rule 4, reported (the readout; E041's live val BCE minima from `tables/q020_diagnosis.txt`, section 1; E041's
fixed-weight gaps from E041, Analysis, item 3):

| | width 128, 8 heads | 8 blocks | E041 |
|---|---|---|---|
| parameters | 801,929 | 406,533 | 206,597 |
| multiply-adds per event | 6.4413M (3.833 times) | 3.2861M (1.955 times) | 1.6804M |
| seconds per epoch (median between validation records) | 423.5 (2.36 times) | 334.1 (1.86 times) | 179.5 (seeds 1-5) |
| session seconds; c over E041's seeds 1-5 (mean 7,245.9 s) | 16,917.6; 2.3348 | 13,359.7; 1.8437 | 7,008.4-7,752.0 |
| CPU s to score the 500,000 validation rows at `ema1_best`, 3 threads | 36.1 | 30.2 | 14.8 (seed 1, same process) |
| epoch of the kept EMA-1 | 24 | 27 | 30-31 |
| live val BCE minimum (epoch) | 0.382624 (25) | 0.381153 (28) | 0.38112-0.38200 (36, all five seeds) |
| fixed-weight gap at the kept EMA-1 (val BCE - train BCE) | 0.37571 - 0.36085 = +0.01486 | 0.37593 - 0.36182 = +0.01410 | +0.0093 |
| fixed-weight gap at the final weights (epoch 40) | 0.40522 - 0.32964 = +0.07558 | 0.39009 - 0.34635 = +0.04374 | +0.0157 |
| train / val AUC at the kept EMA-1 | 0.91815 / 0.91110 | 0.91769 / 0.91093 | |
| train / val AUC at the final weights | 0.93233 / 0.90078 | 0.92490 / 0.90536 | |

Rule 3 at stage 1, information only (the rule is read after stage 2): through E041's k-seed fit over seeds 1-5 (A
0.911975, B 0.002979; E050), E041's ensemble of 3c seeds reads 0.911550 against the width (3c = 7.00) and 0.911437
against the depth (3c = 5.53). The arm's seed plus E041's three-seed gain over one seed (+0.001982; the registration's
assumption, not a measurement) gives 0.913082 (+0.001532 above) and 0.912916 (+0.001480); the break-even Gain1 is
+0.000584 and +0.000471. The 2026-12-17 form (one network against E041's ensemble of c seeds): +0.000401 (against
0.910699) and +0.000575 (against 0.910360).

`labmind compare e041-objformer-pairs e049-objformer-w128 e049-objformer-d8` (the live weights at their best epoch, not
the kept EMA-1 the rule reads; I004; Analysis, item 5):

```
grp  config    experiment            n  states       best val_auc       test  epochs  time/run  model.width  model.depth  model.heads
A    da6f2828  e041-objformer-pairs  5  completed:5  0.9080 ± 1.17e-04  -     40      2h00m     64           4            4
B    4f3d0b42  e049-objformer-w128   1  completed:1  0.9076             -     40      4h42m     128          4            8
C    405d8186  e049-objformer-d8     1  completed:1  0.9082             -     40      3h42m     64           8            4
B vs A: val_auc diff -0.00043 (single seed: no test)
C vs A: val_auc diff +0.00021 (single seed: no test)
```

## Analysis
### Stage 1 (2026-12-21; validation rows only)
Scripts: `analysis/q020_readout.py` (the rules) and `analysis/q020_diagnosis.py` (written after the readout, information
only; output `tables/q020_diagnosis.txt` and `.json`; figures `figures/q020-learning-curves` and
`figures/q020-slice-gains`, PNG and PDF, in this record's report folder). No ensemble containing an arm was scored:
those belong to rule 3, after stage 2, and to the next final model's candidates.

1. Decision: **rule 1, both arms lead** (Gain1 +0.002116 and +0.001950 against the threshold 0.0006). Both go to stage
   2, the width first by the rule's order (one seed each does not separate them: width minus depth z 1.5); with
   both leading, the rule names the combined size (width 128 and 8 blocks) as the next size. The
   predictions held: width +0.0005 to +0.0030 (measured +0.0021), depth +0.0003 to +0.0020 (+0.00195, at its top).
2. Where the gain at the kept EMA-1 comes from (`tables/q020_diagnosis.txt` section 1; figure `q020-learning-curves`).
   Both larger networks fit faster: they reach a running training BCE of 0.375 at epochs 23.6 (width) and 25.7 (depth)
   against 31.2-31.8 for E041's five seeds. At equal running training BCE the two arms' live weights sit on either side of
   E041's: at 0.375 the width's live val AUC (0.90677) is below all five E041 seeds (0.90710-0.90726) and its live val
   BCE worse (0.38449 against 0.38312-0.38336), while the depth's (0.90775) is above all five and its val BCE better
   (0.38239); at 0.370 they read 0.90752 and 0.90811 against 0.90781-0.90806. The 1-epoch EMA's lead
   over the live weights is about the same in all three sizes at the same epoch and falls with the learning rate (epoch
   24: width +0.00422, depth +0.00387, E041 +0.00411 with seeds +0.00343 to +0.00493; epoch 30: +0.00234, +0.00262,
   +0.00215; over epochs 10-40 the width's lead exceeds E041's mean by +0.00019 on average and lies inside E041's seed
   range in 20 of 31 epochs, the depth's by +0.00016, in 21). At each run's kept epoch the live weights read 0.90688
   (width, epoch 24), 0.90742 (depth, 27) and 0.90643-0.90715 (E041, 30-31; five-seed mean 0.90690), and the EMA's lead
   there is +0.00422, +0.00352 and +0.00172 to +0.00247 (mean 0.00209). Against E041's five-seed means the gain splits
   into live weights plus lead as -0.00002 + 0.00213 (width) and +0.00052 + 0.00143 (depth): the width's gain is the
   larger lead, while about a quarter of the depth's is a better fit of its live weights (rigor review, 2026-12-21). The larger networks reach that live level 3-7 epochs
   earlier, at lr 0.36 and 0.25 of its peak with 10.5% and 5.9% of the schedule's lr integral left, against 0.13-0.16
   and 2.1-2.8% for E041. Inference, not tested: the width's gain at the kept EMA-1 is the larger averaging lead at the
   higher learning rate that its faster fit reaches before the val BCE turns, with no better validation fit of the live
   weights for a given training fit; for the depth this accounts for about three quarters of the gain. E041 over a schedule that keeps the lr higher when it reaches that fit (agenda Next up 1d,
   60 epochs) would separate the two: if E041 then gains as much, the gain came from the speed of the fit, not from more
   capacity at the same fit.
3. After the peak (section 1; rule 4's gaps). From epochs 25 (width) and 28 (depth) the larger networks overfit:
   their live val BCE is lowest there (E041: epoch 36 in all five seeds) and rises +0.02260 and +0.00894
   to epoch 40 (E041 +0.00044 ± 0.00022). Over epochs 30-40 the running training BCE falls by 0.0297 and 0.0202 (E041
   0.0109-0.0114) while the live val BCE rises by 0.0219 and 0.0077 (E041 falls by 0.0011-0.0027); the running gap
   stays above +0.002 from epochs 13 and 19 on (E041 23-25) and reaches +0.0751 and +0.0436 at epoch 40 (E041 +0.0156 to
   +0.0166). At fixed weights the gap is +0.01486 and +0.01410 at the kept EMA-1 and +0.07558 and +0.04374 at the final
   weights, against E041's +0.0093 and +0.0157; the width's final weights come close to E035's BatchNorm MLP (+0.0829;
   lesson `on-higgs-a-small-transformer-over-the-six-reconstructed-obje`, Evidence). The EMA-1 loses 0.00988 and
   0.00532 from its peak to epoch 40 (E041 0.00102 ± 0.00007), and the live weights end at 0.900784 and 0.905360 (E041
   0.90787 ± 0.00014). The kept EMA-1 is read before most of this, so the rule's number does not carry it, but the last
   16 (width) and 13 (depth) of the 40 epochs did not improve the kept model. One seed per arm: stage 2 shows whether it
   repeats.
4. The stop reason `early_stopping` (anomaly in `labmind status`). All seven runs set `train.early_stopping` {monitor:
   val_loss, patience: 10, min_rel_improvement: 1e-5, min_epochs: 40} with `max_epochs: 40` (config.yaml), so none can
   stop before epoch 40. Replaying MonitorBased on each logged live val BCE (`higgs.stopping.replay`, section 2): the
   width's val BCE last improved at epoch 25, the countdown reached 0 at epoch 35 (summary.json `es_trigger.epoch` 35;
   event `early_stopping_deferred` at 35; stdout.log "early stopping would trigger at epoch 35 (val auc 0.90428);
   continuing to min_epochs=40, weights kept as es_trigger") and stood at -5 at epoch 40; the depth's: 28, 38 and -2;
   every E041 seed's val BCE last improved at epoch 36, its countdown stood at 6 at epoch 40, with no trigger. At the end
   of an epoch `src/higgs/train.py` (l.939-942) tests `would_stop and done >= min_epochs` before `done >= max_epochs`, so
   at epoch 40 a countdown at or below 0 is labelled `early_stopping`, although the run ends there either way. Both arms
   ran all 40 epochs (390,600 steps, summary.json) through the full cosine to lr 1e-5 (stdout.log), as E041's seeds did;
   the kept EMA-1 is chosen by val AUC whatever the stop reason; the extra `checkpoints/es_trigger.pt` (epochs 35 and
   38) enters no rule. The label changes nothing in the runs or the rules; what it records is item 3, a live val BCE
   that had not improved for at least 10 epochs by epoch 40.
5. The width arm's live best (0.907564 at epoch 26, the `labmind status` "best"), below E041's (0.907855-0.908171 at
   epochs 36-38). From items 2-3: its EMA-1 peaks at epoch 24, where the live weights of every size trail their EMA by
   about 0.004; its live weights gain only to epoch 26 and then decline with its val BCE, so its live best stays 0.00354
   below its kept EMA-1 (depth 0.00272). E041's live weights keep improving after its EMA-1 peak, while its val BCE
   still falls (to epoch 36) and the lead shrinks with the lr; their best is 0.00094-0.00112 below its kept EMA-1. The
   live best thus measures when the val BCE turns relative to the lr schedule, not the network the run keeps: it ranks
   the width arm last of the three, the rule's kept EMA-1 first. This is I004's concern (generated tables read the live
   weights' best epoch); the `labmind compare` table above shows it.
6. Where the larger networks gain (sections 3 and 5; figure `q020-slice-gains`; single networks at the kept EMA-1
   against the mean of E041's five seeds, in q018's slices, whose row counts the script checks against
   `q018_slices.json`). Both arms are above all five E041 seeds in each of the 152 slices of at least 40,000 rows: width
   +0.00113 to +0.00425 (median +0.00208), depth +0.00102 to +0.00389 (median +0.00199); over E041's best seed in
   each slice the smallest margins are +0.00076 and +0.00069. The slices are overlapping partitions (19 families) of the
   same 500,000 rows, scored with one network per arm: they show that the gain is broad, not that it replicates. The
   arms gain most where E041 is
   weakest and where it had gained most over E031: m_bb decile 0 (+0.00425, +0.00389), m_wbb decile 0 (+0.00384,
   +0.00347), m_wwbb decile 0 (+0.00344, +0.00343), m_jj decile 9 (+0.00302, +0.00303), the smallest jet-jet ΔR decile
   (+0.00389, +0.00275), the lowest sum of jet pT decile (+0.00341, +0.00285), no jet at the top b-tag level (+0.00352,
   +0.00305, against +0.00167 and +0.00157 with two). The width gains least at the Higgs peak (m_bb decile 5: +0.00113;
   depth +0.00202); both gain little at the W peak (m_jj decile 3: +0.00152, +0.00108) and at the highest jet-1 pT
   decile (+0.00155, +0.00102). Across the
   152 slices the two arms' gains correlate (r +0.731); each correlates with E041's gain over E031 (r +0.607, +0.598)
   and against E041's own slice AUC (r -0.691, -0.692). The late decline (section 4: the live weights' slice AUC at
   epoch 40 minus at the kept EMA-1) runs from -0.01722 to -0.00703 (median -0.01016) for the width, -0.00953 to -0.00386
   (median -0.00551) for the depth and -0.00223 to -0.00070 (median -0.00112) for E041. It is largest where the arms
   gained most (r -0.708 and -0.689 between gain and decline; m_bb decile 0: -0.01668 and -0.00953, E041 -0.00223) and
   follows E041's own decline across the slices (r +0.866, +0.876). Inference: low-AUC slices move most under any change
   of the network, so this pattern does not show that the extra capacity fits noise in those regions in particular.
7. Scores (section 6). Signal efficiency at background efficiency 0.001, 0.01, 0.1, 0.3 and 0.5 above E041's mean by
   +0.0030, +0.0030, +0.0059, +0.0029, +0.0012 (width) and +0.0045, +0.0050, +0.0050, +0.0031, +0.0010 (depth). Val BCE
   0.37571 and 0.37593 (E041 0.37908-0.37988). Both are more overconfident than E041: logistic slope 0.941 and 0.949,
   ECE 0.0085 and 0.0071, against 0.967-0.970 and 0.0042-0.0047; calibration does not change the AUC.
8. How they err (section 7). Spearman rank correlation of the scores with E041's seeds: 0.9853-0.9857 (width) and
   0.9848-0.9849 (depth), against 0.9850-0.9871 between E041's seeds; width with depth 0.9864. The larger networks order
   the events about as differently from E041 as E041's seeds differ among themselves.
9. Caveats: one seed per arm (stage 2 measures the seed noise); the kept epoch is the best of 40 readouts on the same
   validation rows that the rule reads, as for E041; lr 2e-3 was not re-tuned for the larger sizes (Setup); the CPU
   times ran at 3 threads and the readout notes that other jobs may have shared the machine.
10. Rigor review (2026-12-21; rules 1 and 4, the pre-rule checks, the diagnosis, test hygiene): accept with caveats.
   Rule 1's reading, the checks and the stop-label explanation stand as written; item 2's split was corrected (the
   width's gain is the EMA's lead, a quarter of the depth's a better live fit) and items 3 and 6 reworded at its request
   (overfit; the slices show breadth, not replication). "Width first" is the rule's order, not a finding (z 1.5). The
   generated READMEs of this record and E050 print the ledger's test AUCs of E041's seeds 1-3 (0.9093, 0.9090, 0.9091)
   from E045's registered look, already in E045's record; no q020 run was evaluated on test (ledger: 22 entries).

## Follow-ups
- Stage 2 (rule 1, both arms lead): seeds 2 and 3 of the width arm, then of the depth arm, same configs; from the stage-1
  session times about 2 x 16,917.6 s (9.4 h) and 2 x 13,359.7 s (7.4 h) alone on the GPU. Rule 2 then compares each
  arm's three-seed mean with E041's seeds 1-5 (mean 0.908999), and rule 3 reads the adoption.
- The combined size (width 128 and 8 blocks) is the next size under rule 1, about 4.32 times E041's step time
  (2026-12-20 benchmark).
- From the diagnosis, not from a rule (Analysis, items 2-3): the larger networks' val BCE turns at epochs 25-28, and
  the width's gain at the kept EMA-1 is the EMA's larger lead at a higher lr (about three quarters of the depth's).
  The overfitting is recorded as issue I010-object-transformers-at-part-s-width-or-d (2026-12-21).
  Two hypotheses for registrations of their own: E041 over 60 epochs (agenda Next up 1d), which separates the speed of the fit from capacity; and, for a larger
  size, a schedule or regularization matched to it (fewer epochs or more weight decay).
- If neither arm leads: capacity is not E041's limit at lr 2e-3 under this recipe; the remaining levers are the rate
  for the larger size (a 10-epoch check at 1e-3), the schedule (E041 over 60 epochs, agenda Next up 1d) and E046's
  lepton frame.
- The next final model's registration lists its candidates: T, T over E033's eight copies, the five-seed T of E050 and
  its eight-copy mean, and the ensemble of any arm adopted under rule 3.
