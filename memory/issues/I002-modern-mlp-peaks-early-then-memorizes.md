---
type: issue
id: I002-modern-mlp-peaks-early-then-memorizes
title: Modern AdamW MLPs peak at epochs 11-29, then lose up to 0.031 val AUC by their
  final weights
status: mitigated
severity: high
phase: done
metric: loss
evidence: [E006-modern-mlp-baseline-5x512-silu-adamw-cos, E007-learning-rate-1e-3-and-4e-3-against-2e-3,
  E009-training-length-120-epochs-against-40-co, E010-width-5x1024-against-5x512-both-at-learn]
sources:
- arxiv:2405.13698
- arxiv:1711.05101
- arxiv:2407.04491
- arxiv:2509.14786
- arxiv:2106.11189
- arxiv:1907.10905
- arxiv:2002.01427
- arxiv:1706.05394
- arxiv:1710.09412
- arxiv:2411.18704
- arxiv:1803.05407
- arxiv:2106.11959
- arxiv:1705.08292
- arxiv:2209.06053
- arxiv:2010.01412
- arxiv:1609.04836
- arxiv:2007.00151
- arxiv:1410.3469
experiments: [E011-i002-screen-control-the-lr-4e-3-modern-m, E012-weight-decay-1e-3-against-1e-4-for-the-l,
  E013-weight-decay-1e-2-against-1e-4-for-the-l, E014-weight-decay-2e-2-against-1e-4-for-the-l,
  E015-dropout-0-1-on-every-hidden-layer-of-the, E016-dropout-0-2-on-every-hidden-layer-of-the,
  E017-training-on-random-symmetry-copies-for-t, E018-cut-out-on-the-inputs-of-the-lr-4e-3-mod,
  E019-weight-decay-2e-2-at-120-epochs-the-regi, E020-weight-decay-4e-2-against-2e-2-for-the-l,
  E021-symmetry-copies-on-top-of-weight-decay-2, E022-final-model-of-i002-weight-decay-2e-2-at]
tags: [modern-mlp, adamw, overfitting, memorization, regularization]
created: '2026-12-13'
updated: '2026-12-15'
metric_mode: min
---

## Symptom
The modern MLP recipe of q006 (SiLU MLP, AdamW with weight decay 1e-4 on weight matrices, batch 1024, cosine
schedule with one warm-up epoch to min_lr 1e-5, `select: final`; `configs/modern/`) reaches its best validation
AUC early and then loses it. In all ten runs that trained (5x512 at lr 1e-3, 2e-3 and 4e-3; 5x512 for 120 epochs;
5x1024 at lr 1e-3; two seeds each) val AUC peaks at 0.87051-0.87237 at epochs 11-29 and falls to the last epoch.
Peak minus final per arm, seeds 1 / 2 (paired DeLong; `analysis/q006_val_slices.py` section 1): control (2e-3)
+0.0065 / +0.0068, lr 1e-3 +0.0127 / +0.0122, lr 4e-3 +0.0011 / +0.0012, 120 epochs +0.0233 / +0.0252, 5x1024
+0.0307 / +0.0297. At the final weights (`eval/val.json`, the registered checkpoint) val AUC is 0.8404-0.8713
against E003's DN at 0.88307 ± 0.00178, and val BCE (`loss`) is 0.4547-0.6937 against the DN's 0.4259 ± 0.0029
(E006, Analysis).

Issue metric: val BCE at the final weights (`loss` in `eval/val.json`, minimize), read by a script written before
the runs, with seeds paired, since the metric is heavy-tailed (the two 5x1024 seeds end at 0.694 and 0.677).
`labmind compare --also loss` reads `loss` at the best-AUC epoch, which hides the problem. The rigor review of
2026-12-14 attached conditions to it. From 52 to 80% of the BCE rise from peak to final weights is monotone
miscalibration, so a change that only recalibrates (temperature scaling, label smoothing, a smaller output scale)
can lower the metric without changing the ranking: every fix is also judged on the final-weights val AUC against
the unfixed lr 4e-3 control on the same seeds, with a recalibrated BCE and the fixed-weight gap on the same 500k
training rows reported alongside, and post-hoc recalibration does not count as a fix. On the lr 4e-3 baseline the
late rise is only 0.009-0.012 of a 0.031 excess over the DN (+0.0024 after isotonic recalibration), so there the
metric mostly measures the gap already present at the peak. A fix that only delays the onset can look like a cure
at a fixed 40-epoch budget; before I002 is called resolved, the fixed-weight gap or a longer schedule must confirm it.

The networks fit the training rows ever better while validation worsens. The gap between val BCE and the BCE of a
fixed set of 500k training rows (drawn with seed 20261213; the fixed-weight training BCE 0.3830 agrees with the
logged 0.3832) is 0.021-0.044 at the peaks and 0.048-0.41 at the final weights, largest for 5x1024, against
0.0045-0.0063 for the DN at its stop at a similar training BCE of 0.415-0.425 (`analysis/q006_checkpoints.py`
sections 1-3). A few logits grow extreme: from the peaks to the final weights the largest |logit| rises from 29-908
to 296-5,217 (the logit SD, which follows those extremes, from 2.30-3.18 to 3.71-16.08), while the bulk spreads
little (interquartile range / 1.349 from 2.03-2.36 to 2.35-3.95); the calibration slope at the final weights is
0.33-0.84 against 0.98-0.99 for the DN (unclipped checkpoint logits; `q006_checkpoints.py` section 2,
`q006_val_slices.py` section 3). The 120-epoch arm peaks at the same epochs as
the 40-epoch control (16 / 18 against 16 / 17) and starts to decline at epochs 27-30 while its learning rate is
still 0.86-0.89 of the peak, so the decline follows the passes over the data, not the anneal
(`analysis/q006_curves.py` sections 1-2 and 6). Seen in both seeds of every arm that trained.

Where the models fail against the DN (`analysis/q006_val_slices.py` sections 2-4, lr 4e-3 at the final weights
against E003): the DN leads in every decile of all 13 continuous inputs, by +0.0079 to +0.0187 AUC (median
+0.0120), most in the mass tails (m_jj decile 10 +0.0187, m_jjj decile 10 +0.0183, m_wbb decile 1 +0.0181) and
least mid-range (m_jj decile 4 +0.0079); by the number of b-tagged jets (0 / 1 / 2) +0.0178 / +0.0157 / +0.0112.

## Diagnosis
The decline is overfitting: the networks fit the training rows ever better while validation worsens. The rigor
review of 2026-12-14 accepted this diagnosis with caveats, after checking the alternatives:
- An evaluation or pipeline difference between the modern and DN paths: ruled out. Both use the paper split, all
  28 inputs, the same 500k validation rows and the same evaluation code (`git diff 74ec760 1a66618 -- src/higgs`
  is empty); a float64 recomputation from the checkpoints reproduces the stored val AUC and BCE of all 5 DN seeds
  and all 12 q006 runs; the DN measured with the same fixed-weight procedure shows a gap of 0.0045-0.0063.
- A shift between training and validation rows: ruled out. A gradient-boosted classifier trained to tell 500k
  training rows from the 500k validation rows reaches a held-out AUC of 0.5005 (SE about 0.0008), with or without
  the label as an input (`analysis/q006_review_shift.py`). The training BCE does not depend on which training rows
  are used: 0.3823 / 0.3845 / 0.3843 on random / first / last 200k rows at the control's seed-1 final weights,
  against 0.4723 on validation; 0.4206 / 0.4221 / 0.4228 for DN seed 5, against 0.4268
  (`analysis/q006_review_gap.py`). The 500k training subset has a positive fraction of 0.5303, validation 0.5302.
- Overconfidence without overfitting: ruled out. The AUC, which no rescaling changes, falls; training BCE falls
  and training AUC rises while validation worsens; after the best monotone recalibration (isotonic, fitted on
  validation itself, so an upper bound) part of the val BCE rise from peak to final remains, seed 1: control
  +0.0114, lr 1e-3 +0.0222, lr 4e-3 +0.0024, 120 epochs +0.0384, 5x1024 +0.0489
  (`analysis/q006_review_recalib_iso.py`).
- The match of the fixed-weight and the logged training BCE (0.3830 against 0.3832) rules out only a train/eval
  mode or logging discrepancy, since the network has no dropout or batch normalization.

Memorization in the strict sense, a training AUC above anything reached on unseen data, is the extreme of it and
holds in 4 of 5 arms: training AUC 0.907-0.951 at lr 1e-3 and 2e-3, over 120 epochs and at 5x1024, against 0.8857
for the best DN seed and the paper's best test AUC of 0.893. It does not hold at lr 4e-3, the next baseline
(training AUC 0.894): that arm overfits (fixed-weight BCE gap 0.048-0.052, AUC gap 0.023) but declines little after
its peak (+0.0011 / +0.0012), and its shortfall against the DN is already present at the peak.

Candidate causes and what the runs show:
1. Too little explicit regularization. Decoupled weight decay at lr x 1e-4 shrinks the weights by only 2-11% over
   a run (whole-run shrink factors 0.980 at lr 1e-3, 0.962 at 2e-3, 0.925 at 4e-3, 0.889 over 120 epochs;
   `q006_curves.py` section 4), and there is no dropout. Not tested directly.
2. Capacity times passes. The widest arm (5x1024) and the longest (120 epochs) end worst, and the decline tracks
   passes. Against it as the whole story: the DN trains for 843-893 passes without overfitting.
3. Large-batch AdamW lacks the implicit regularization of the DN's small-batch SGD (batch 100, momentum 0.99,
   annealed step). For: the DN's gap is 0.005; a larger step fits the training rows less (final training BCE 0.356
   at lr 1e-3, 0.382 at 2e-3, 0.407 at 4e-3), although the 4e-3 weights end the largest (norm 973-976 against
   636-644 at 2e-3), and at 4e-3 30-83% of the units in hidden layers 3-4 are dead, so a lower effective capacity
   may explain part of it. Confounded: batch, optimizer, width and activation all differ between the DN and these
   runs.
4. Unnormalized weight growth and dead units: hidden weight matrices end at up to 56 times their initial norm, and
   58-97% of last-hidden-layer units are dead at the final weights; the dead share does not grow from peak to
   final, so it does not explain the decline (the 8x512 collapse is I003).
5. Overconfidence is part of the form the overfitting takes, not its cause: a monotone recalibration removes
   52-80% of the val BCE rise from peak to final weights, a linear rescaling of the logits (a + b·z) 23-72%, least
   at lr 4e-3, whose rise sits in a few extreme logits (both seeds; `analysis/q006_review_recalib.py`,
   `q006_review_recalib_iso.py`).
Even at their peaks the modern networks generalize worse than the DN (gap 0.021-0.044 against 0.005), so stopping
early alone cannot close the gap to E003.

Confirmation, 2026-12-15 (q010: E019-E021; registered readout `analysis/i002_confirm_readout.py`; diagnosis
`analysis/i002_confirm_diagnosis.py`; figures `i002-confirm-*` of the report). With weight decay 2e-2 the decline
sets in late in the anneal and is not removed. Over 120 epochs (E019) the live weights reach their lowest val BCE at
epochs 96, 96 and 93 (learning rate 10-12% of its peak) and end 0.00405, 0.00509 and 0.00273 above it, while the
fixed-weight training BCE keeps falling (val-train gap +0.042 to +0.047 at epoch 120, E014 +0.025 to +0.027). The
registered rule, read on the live weights, called this inconclusive. A post hoc reading of the logged 1-epoch weight
EMA (reported alongside in E019, not registered) shows a larger decline: the EMA is best at epochs 88, 86 and 85
(learning rate 17-20% of the peak; val AUC 0.89351 ± 0.00196, val BCE 0.40841 ± 0.00345) and falls by 0.0042-0.0054
in val AUC and rises by 0.0111-0.0137 in val BCE by epoch 120. The live weights' rule missed most of it because they
kept improving as their iterate noise shrank with the learning rate, which offset the decline: at the EMA's best
epochs they read 0.88537, 0.88894 and 0.88784, below their own final 0.88681, 0.88900 and 0.89044 (rigor review,
2026-12-15). Part of the EMA's fall may be lost averaging benefit rather than memorization; the training BCE of the
EMA at its best epoch, which would separate the two, was not measured. With decay 2e-2 the EMA peak sits late in the
anneal at both lengths (epochs 32-33 of 40, at 8-10% of the peak learning rate; epochs 85-88 of 120, at 17-20%), so it
moves with the schedule, while at
decay 1e-4 the live peak stayed at a fixed number of passes (E009, lr 2e-3: epochs 16 and 18 of 120, 16 and 17 of
40). Card
arxiv:2411.18704 found memorization in the EMA "as the learning rate is decayed, and not due to continued training"
(l.1111). The rise is milder in form than the control's: from `es_trigger.pt` (epochs 103-106) to the final weights
the val BCE rises by 0.0011-0.0021, of which 0.0012-0.0016 is calibration (Platt slope from 0.89-0.90 to
0.855-0.869) and −0.0001 to +0.0008 ranking; it is spread over the bulk (27 of 30 logit deciles worsen; largest
|logit| 40-43). It is strongest where data are sparse: on the 0.9% of validation events with no b-tagged jet, E019
loses 0.0095 val AUC to E014 in every seed pair, while its training BCE there is 0.057 lower (gap +0.153 against
+0.056). Stronger decay is no way out: at 4e-2 (E020) training repeatedly collapses to a constant output in epochs
5-18 (I003) and ends underfit (gap +0.004, still improving). Symmetry copies on top of decay 2e-2 (E021) gave no
detectable gain at 40 epochs (val BCE +0.0007 against E014, Welch p 0.85; seeds 2 and 3 lower, seed 1, a slow fit
from epoch 10 on with no instability, higher).

## Literature
Phrasings of the problem for the search (2026-12-14):
- The symptom: an MLP on a large tabular binary classification task (10M training rows, 28 continuous inputs)
  reaches its best validation AUC after 11-29 epochs; afterwards the training loss keeps falling, the validation
  loss rises and a few predictions become extremely confident.
- Machine learning: overfitting; the generalization gap; memorization of training labels; overfitting from
  repeated epochs over the same data; calibration drift during training.
- Optimization: the implicit regularization of small-batch SGD and its loss at large batch (the large-batch
  generalization gap, sharp and flat minima); adaptive optimizers generalizing worse than SGD with momentum; the
  effective strength of decoupled weight decay (lr x wd per step) and its interaction with the schedule.
- Tabular deep learning: regularizing MLPs for tabular data (dropout, weight decay, combinations of regularizers,
  early stopping on validation loss); normalized residual MLPs; ensembles and weight averaging.
- High-energy physics: overtraining, the field's name for overfitting; data augmentation with the detector's
  symmetries (azimuthal rotation, reflections), in scope by the user's decision of 2026-12-13.
- Noisy labels: if the classes overlap as much as the AUC ceiling on HIGGS suggests (no published model above a
  test AUC of 0.893, agenda Decision log 2026-12-13), the training labels hold much randomness that a network can
  memorize; methods for learning with noisy labels (label smoothing, mixup, early-learning regularization) address
  that mechanism.

Search record, 2026-12-14 (papers seen but not read are named as "arXiv <number>", without a card, since
this study does not rely on them; fix workflow step 2; arXiv via `labmind lit search`, forward citations via `labmind lit
citations`; queries also in `memory/literature/queries.jsonl`). Phrasing, query, what it found:
- Strength of decoupled weight decay and its scaling with training length: `ti:"weight decay" AND abs:AdamW AND
  abs:"dataset size"`, `ti:"weight decay" AND abs:timescale` found arxiv:2405.13698 (card) and arXiv 2505.13738
  (one-epoch LLM regime, not fetched). Forward citations of 2405.13698 with "epochs overfitting" led to the
  data-constrained line; `ti:"pre-training under infinite compute"` found arxiv:2509.14786 (card). Seen, not fetched:
  arXiv 2310.04415 (why weight decay), arXiv 1810.12281 (three mechanisms), arXiv 2305.17212 (rotational equilibrium),
  arXiv 2610.37842 (data-constrained scaling).
- Adaptive optimizers generalizing worse than SGD: `ti:"adaptive gradient methods" AND abs:generalize`, `abs:Adam AND
  abs:SGD AND ti:generalization AND abs:"generalize worse"`, `ti:"marginal value of adaptive gradient methods"`,
  `ti:"SGD generalizes better than Adam"`, `ti:"switching from Adam to SGD"` found arxiv:1705.08292 (card);
  arXiv 2010.05627, arXiv 1712.07628, arXiv 1806.06763 not fetched.
- Large-batch generalization gap, sharp minima: `ti:"large-batch" AND ti:"generalization gap"`, `abs:"large batch" AND
  abs:"sharp minima" AND abs:generalization` found arxiv:1609.04836 (card); arXiv 1705.08741 not fetched.
- Memorization, learning with noisy labels: `ti:memorization AND ti:"noisy labels" AND abs:"early learning"`,
  `ti:"closer look at memorization"`, `ti:mixup AND ti:"empirical risk minimization"`, `ti:"sharpness-aware
  minimization" AND abs:"label noise"`, `ti:"label smoothing" AND abs:"label noise"` found arxiv:2007.00151,
  arxiv:1706.05394, arxiv:1710.09412, arxiv:2010.01412 (cards); label smoothing under noise (arXiv 2003.02819,
  arXiv 2106.04149) not fetched, since label smoothing is excluded by this issue's conditions and harmed RealMLP's
  AUC (arxiv:2407.04491, l.1293).
- Multi-epoch overfitting on large tabular data: `abs:"one-epoch" AND abs:overfitting AND abs:"click-through"`,
  `abs:"multi-epoch" AND abs:overfitting AND abs:recommendation`, `abs:overfitting AND abs:"second epoch" AND
  abs:tabular` (0 hits) found arxiv:2209.06053 (card); arXiv 2305.19531, arXiv 2407.01607 not fetched (same
  sparse-ID mechanism).
- Overtraining (high-energy physics): `abs:overtraining AND abs:"neural network" AND abs:"signal" AND abs:background`
  in hep-ex, hep-ph, physics.data-an (0 hits), `abs:overtraining AND abs:"deep"` (nothing on collider classifiers),
  `abs:overfitting AND abs:"neural network" AND abs:collider AND abs:regularization` (0), INSPIRE citations of
  arxiv:1402.4735 filtered by "overtraining" (0) and "overfitting regularization" (11, none about ML). No fix specific
  to the field beyond those found under the other phrasings.
- Augmentation with physical symmetries: `ti:"data augmentation" AND abs:group AND abs:invariance AND abs:variance`
  found arxiv:1907.10905 (card, theory); `abs:augmentation AND abs:"azimuthal" AND abs:"neural network"` found nothing
  on collider data beyond arxiv:2002.01427 (card since 2026-12-13).
- Re-read for this issue from existing cards: arxiv:2411.18704 (Sec. "Label Noise"), arxiv:1711.05101 (App.
  "Normalized Weight Decay"), arxiv:2407.04491 (defaults table), arxiv:2002.01427, arxiv:1803.05407, arxiv:1410.3469,
  arxiv:2106.11189 (search-space table and supplement, for how its single regularizers were tuned).

What each card contributes (locations in the cards):
- arxiv:2405.13698: AdamW's weights are an EMA with timescale tau_epoch = 1/(lr x wd x N/B) (Eq. `eq:tauepoch`,
  l.668), optimal between one epoch and the run length for multi-epoch training (l.984). q006 at wd 1e-4: 256 / 512 /
  1,024 epochs at lr 4e-3 / 2e-3 / 1e-3, against 40-epoch runs; the range maps to wd 6.4e-4 to 2.6e-2 at lr 4e-3.
- arxiv:1711.05101: normalized decay lambda = lambda_norm sqrt(b/(BT)), lambda_norm 0.025-0.05 (App. "Normalized Weight
  Decay", l.875, l.992), i.e. torch wd 0.01-0.02 at lr 4e-3.
- arxiv:2407.04491: RealMLP-TD's default per-step shrink lr x wd = 0.04 x 0.02 (l.999, l.1018), 2,000 times q006's.
- arxiv:2509.14786: AdamW models overfit as epochs or parameters grow; optimal decay over 30 times the default
  (l.408), larger for larger models (l.712); high decay lags early and wins late (l.714); it moves the overfitting
  point later and lower (l.826), so a 40-epoch result does not separate delay from removal.
- arxiv:1706.05394: of the regularizers compared, dropout hinders memorization of noise most (l.575-576).
- arxiv:1710.09412: mixup and dropout against corrupted labels, best and last epoch (Table `table:corrupt`,
  l.514-528).
- arxiv:2010.01412: SAM's robustness to flipped labels (Table `tab:noisy_cifar`, l.809-813), two backward passes per
  step (l.698).
- arxiv:2411.18704: an EMA at a high lr resists memorizing noisy labels; memorization sets in as the lr decays
  (l.1111, Appendix "Continued training at constant Learning Rate", l.1824).
- arxiv:1705.08292: adaptive methods generalize worse even at lower training loss (l.264); Adam peaks early on the
  development set while still improving on training data (l.342).
- arxiv:2209.06053: 10.07M rows, batch 1024, Adam, BCE, AUC: fast optimizers overfit across epochs more than SGD
  (l.435-441); decoupled weight decay (values in a figure only) and dropout did not help (l.446, l.463-467); its
  mechanism (sparse ID embeddings, l.509, l.669) is absent from HIGGS.
- arxiv:1609.04836: its large-batch gap is explicitly not peak-then-decline overfitting (l.219) and uses batches of
  10% of the data (l.200): batch size is not supported as I002's main cause.
- arxiv:2007.00151: ELR assumes a true class that dominates early predictions (l.385); with overlapping classes its
  term pushes predictions to 0 or 1 (card, Ambiguities 1), so it does not fit this data.
- arxiv:1907.10905: under exact invariance, augmentation lowers the Rademacher complexity of the loss class (l.645);
  in HIGGS only 11 of 28 columns move under the symmetries (card, Ambiguities 2).
- arxiv:2106.11189: on its 98K-row OpenML subset of UCI HIGGS, weight decay and dropout, each tuned on validation
  (`Text/7_supplementary.tex` l.160; ranges [1e-5, 0.1] and [0, 0.8], `Tables/cocktail_search_space.tex` l.14-20),
  reached 67.80 and 66.87 test balanced accuracy against 67.75 for the plain network, cut-out 71.93 and cut-mix 73.13
  (`Tables/result_table.tex` l.27); one split, no uncertainty given (card, Ambiguities 2).
Every card named in this record: `labmind lit verify` VERIFIED (2026-12-14).

## Candidate fixes
Ranked 2026-12-14 by expected effect on the issue metric per unit of compute. On the lr 4e-3 baseline only
0.009-0.012 of its 0.031 excess val BCE over the DN is the late rise; the rest is the gap already present at the
peak, so fixes that act on both rank first. Locations are in the Literature section and the cards.
1. Stronger decoupled weight decay at lr 4e-3: `optim.weight_decay` 1e-3 and 1e-2 (now 1e-4). AdamW's weights average
   the updates over tau_epoch = 1/(lr x wd x steps per epoch), 256 epochs at wd 1e-4 and lr 4e-3 against a 40-epoch
   run (arxiv:2405.13698, Eq. `eq:tauepoch`); the optimum lies between one epoch and the run length (l.984), wd 6.4e-4
   to 2.6e-2 here; the normalized rule of arxiv:1711.05101 gives 0.01-0.02; RealMLP decays 2,000 times more per step
   than q006 (arxiv:2407.04491, l.999, l.1018), and removing its decay costs +0.8 [-0.2, 1.8]% error, not significant
   (ablation table); in AdamW pre-training the optimal decay was over 30 times the default (arxiv:2509.14786, l.408).
   Against: tuned decay gave 67.80 against 67.75 balanced accuracy on a 98K-row OpenML subset of UCI HIGGS (the Higgs
   subset below; one split, no uncertainty given; arxiv:2106.11189, `Tables/result_table.tex` l.27), and decoupled
   decay neither improved a model of 10M click-through rows nor eased its one-epoch overfitting, a different mechanism
   (arxiv:2209.06053, l.446). Fits causes 1 and 4 and the decline that tracks passes. Config only, 0.3 h per 40-epoch
   seed. Caveats: the timescale optimum was observed on networks with normalization layers (ResNet-18, ViT, NanoGPT;
   arxiv:2405.13698, l.1475, l.1789-1808), and on this unnormalized MLP stronger decay also shrinks the logits, so
   part of a BCE gain may be calibration (the AUC and recalibrated-BCE conditions decide); high decay moves the
   overfitting point later (arxiv:2509.14786, l.826), so the winner is confirmed at 120 epochs (0.9 h per seed). To
   test: E012-E014 (wd 1e-3, 1e-2 and 2e-2; the third was added at design time on 2026-12-14 to reach the upper end of
   the normalized rule), queue q008. Tested 2026-12-14: 1e-3 inconclusive (E012), 1e-2 and 2e-2 supported (E013,
   E014); E014 is the decay candidate and the best single fix of the screen (Resolution). Its registered 120-epoch
   rerun is E019, with 4e-2 (E020) to close the bracket, queue q010. Tested 2026-12-15: 4e-2 refuted (E020: val BCE
   +0.01504 ± 0.00054 against E014, repeated collapses in epochs 5-18, I003); 2e-2 at 120 epochs inconclusive on
   removal against delay (E019) and chosen as the final configuration by E019's registered rule (val BCE 0.42072 ±
   0.00327, val AUC 0.88875 ± 0.00183 against E014's 0.42623 and 0.88374); the final model is E022.
2. Training on random symmetry copies (agenda Next up 2e): each row, each epoch, gets a random element of the
   8-element group (common azimuthal shift by the measured half-period, azimuthal sign flip, pseudorapidity sign
   flip). Under exact invariance and for a loss bounded in [0, 1], augmentation lowers the Rademacher complexity of
   the orbit-averaged loss class (arxiv:1907.10905, Theorem `thm:rademacher_bound_under_exact_inv`, l.630-650); BCE is
   unbounded, so the bound does not apply to it directly; on HiggsML it was the largest single gain, +7.98 ± 0.05%
   private AMS, for random transformed copies in training together with the mean over eight transformed copies at
   inference (arxiv:2002.01427, `tab:add_test`, l.985-995; 250,000 training events split 80:20, six trainings). This
   arm uses the training copies only, so part of that gain may come from the averaging it leaves out. Labels stay
   hard. Only 11 of 28 columns move, so expect the gap to shrink, not vanish. About 30 lines in the data path, 0.3 h
   per seed; the invariance check of Next up 2b comes first. To test: E017, gated on that check, queue q009 (new code
   behind a switch, commit 6118f60; the check passed on 2026-12-14). Tested 2026-12-14: supported (E017). On top of
   decay 2e-2: E021, queue q010. Tested 2026-12-15: refuted on top of decay 2e-2 (E021: val BCE +0.00070 ± 0.00582
   against E014, Welch p 0.85; no gain detected, seed 1 alone higher); not carried into the final model.
3. Dropout on the hidden layers: `model.dropout` 0.1 and 0.2. Dropout hindered memorization most among the
   regularizers compared (arxiv:1706.05394, l.575-576); at p = 0.7, with a PreAct ResNet-18 on CIFAR-10 with 20%
   corrupted labels, it cut the best / last test error from 12.7 / 16.6 to 8.8 / 10.4, though mixup did better (5.9 /
   6.4; arxiv:1710.09412, Table `table:corrupt`, l.514-518); removing it from RealMLP costs +0.8 [0.2, 1.3]% error
   (arxiv:2407.04491). Against: 66.87 against 67.75 on the Higgs subset (arxiv:2106.11189, l.27); no gain for a
   40M-row DN that was not overfitting (arxiv:1410.3469); no gain for one-epoch overfitting on 10M click-through rows,
   a different mechanism (arxiv:2209.06053, l.463-467). Config only, 0.3 h per seed; the training BCE must then be
   measured at fixed weights in eval mode. To test: E015 and E016, queue q008. Not measured: in all 6 runs training
   collapsed to a constant output by epochs 5-7, with a dead hidden layer (I003's mechanism; I003 holds the
   evidence). The registered rule reads both arms as refuted, but they say nothing about dropout as a regularizer of
   this network; a retest needs a recipe that does not collapse (I003).
4. Cut-out: mask a random subset of input features, labels unchanged. On the Higgs subset cut-out reached 71.93 and
   cut-mix 73.13 against 67.75, the largest single-regularizer gains there (one split, no uncertainty given;
   arxiv:2106.11189, l.27). Caveats: that subset has 59K training rows in the search and about 78K in the refit behind
   the reported numbers (arxiv:2106.11189, `Text/4_experiments.tex` l.14, l.24); masking a jet's pT but not its angles
   makes unphysical events; the paper does not state the mask value. New code, 0.3 h per seed. To test: E018, with the
   symmetry arm in queue q009. Tested 2026-12-14: supported (E018), but 72% of its BCE gain is calibration (it keeps
   0.0055 of 0.0197 after isotonic recalibration), its AUC gain is the screen's smallest (+0.0028) and it costs 30%
   more time per run; not carried into q010 (rigor review, 2026-12-14).
5. Weight EMA as a readout: `train.ema_windows_epochs` [1, 5], read with `--checkpoint ema1|ema5`. On CIFAR-100N (40%
   label noise, ResNet-34) the EMA stopped at its best validation accuracy reached 65.15 ± 0.20 against 55.47 ± 0.35
   for its SGD baseline, and by the end of training it fell back to 55.5% (arxiv:2411.18704, appendix table
   l.1676-1682, l.1111): it delays the decline rather than removing it and cannot touch the peak gap; SWA also
   averages the iterates without changing them, but its recipe continues training at a constant or cyclical learning
   rate (arxiv:1803.05407, Sec. SWA Algorithm, l.404-410); in our reading, an average taken along these annealed runs
   would delay the decline the same way as the EMA. Recorded in every arm as a secondary readout, pre-registered; not
      a fix arm (E011's EMAs of 1 and 5 epochs, and the same in every arm). Measured 2026-12-14: at the control's stop
   the 5-epoch EMA lowers the val BCE by 0.0054-0.0122 and raises the val AUC by 0.0010 in each seed, about 85% of the
   control's post-peak AUC loss, so for AUC at lr 4e-3 "it delays the decline" overstates the case; for E014 the
   EMAs change the val BCE by -0.0009 to +0.0003 (E011, Analysis). Measured 2026-12-15, post hoc on E019's logged
   readouts: the 1-epoch EMA is best at epochs 85-88 (val AUC 0.89351 ± 0.00196), 0.0043-0.0055 above E019's final
   weights, and falls back to them by epoch 120 (Diagnosis, Confirmation). Chosen, with the user's agreement of
   2026-12-15, as the readout of the final model E022: the 1-epoch EMA kept at its best validation AUC, as the card's
   EMA was stopped at its best validation accuracy, if on fresh seeds it beats the final weights by a registered margin
   (E022, rule 4). A readout, not a fix: it keeps the model from before the decline without removing the decline.
6. Pre-norm residual blocks with normalization (agenda Next up 2c; arxiv:2106.11959): on the Higgs subset batch norm
   68.90 and skip connections 68.08 against 67.75, one split with no uncertainty given (arxiv:2106.11189). Set aside
   for I002; first candidate for I003, whose runs will also report this issue's metric.
7. SGD with momentum at batch 1024: adaptive methods generalized worse than SGD on several tasks (arxiv:1705.08292,
   l.316, l.342) and overfit more across epochs on 10M click-through rows (arxiv:2209.06053, l.435-441), but the
   comparison of arxiv:1705.08292 predates decoupled decay (arxiv:1711.05101, l.151, l.619). Set aside: a diagnostic
   for cause 3 if 1-4 fail.
8. Sharpness-aware minimization (arxiv:2010.01412, Table `tab:noisy_cifar`, l.809-813): 95.1 / 93.4 against 84.8 /
   68.8 test accuracy for SGD at 20 / 40% flipped CIFAR-10 labels, at two passes per step. Set aside unless 1-4 fall
   short.
9. Mixup (arxiv:1710.09412): soft targets confound the calibration part of the metric and mixed events are unphysical;
   68.59 against 67.75 on the Higgs subset (arxiv:2106.11189). Set aside.
Not recommended: a smaller batch (the large-batch gap of arxiv:1609.04836 is "not due to over-fitting or
over-training", l.219); early-learning regularization (arxiv:2007.00151 assumes a dominant true class, l.385); label
smoothing (a recalibration-type change this issue excludes; it hurt RealMLP's AUC, arxiv:2407.04491, l.1293); stopping
on val BCE (it hides at most the late rise; with high decay the loss falls slowly at first and wins only late,
arxiv:2509.14786, l.714, so in our reading an early stop would come too early); seed ensembles (a final-model option,
not a fix).

Outcomes of the screen and the rigor review: Resolution.

## Resolution
Mitigated (2026-12-15), decided on validation by E022's registered rules before its test evaluation; study finished
(phase done) with the report `reports/I002-modern-mlp-peaks-early-then-memorizes/` and the troubleshooting lesson
`modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine` (supported). The screen (E011-E018: lr 4e-3 5x512 control and seven
arms, 40 epochs, full data, seeds 1-3; `analysis/i002_screen_readout.py`, written before the runs) decided by E011's
rule, final weights, validation only:
- Weight decay 2e-2 (E014) is the best single fix and the decay candidate: val BCE 0.42623 ± 0.00081 against the
  control's 0.46016 ± 0.00638, lower in all 3 seed pairs by 0.029-0.040 (Welch p = 0.011); 0.0206 of the 0.0339 drop
  survives isotonic recalibration. Val AUC 0.88374 ± 0.00038 against 0.87137 ± 0.00037 (+0.0116 to +0.0131 per seed,
  paired DeLong z 46-51). It peaks at epochs 38-39, within 0.0001 AUC of its final weights; its fixed-weight gap
  halves (0.026 against 0.053) but stays 4-6 times the DN's (0.0045-0.0063).
- Also supported: decay 1e-2 (E013, still declining after its peak at epochs 30-32), symmetry copies (E017) and
  cut-out (E018, mostly calibration). Decay 1e-3 inconclusive (E012). Dropout 0.1 and 0.2 (E015, E016): training
  collapsed, not a measurement of dropout (Candidate fix 3, I003).
- The control (E011) is inconclusive under its own rule (its 5-epoch EMA beat the predicted bound) and reproduced
  E007 bit for bit; it stays the comparator, as registered. Every passing arm is also below the control's 5-epoch
  EMA in every seed.
Rigor review (2026-12-14): accept with caveats. Seven arms share one 3-seed control, so a pass marks a candidate:
with no real effect at least one of seven passes about one time in seven; on the issue metric only E014 stays near p
= 0.05 after a Holm correction over the seven arms (Welch 0.053, paired t 0.045), while the AUC gains of all four
passing arms survive it (Holm-adjusted Welch p <= 0.03). The control's SD comes mostly from a few extreme logits of
seed 3. Not supported: that decay "removes" the decline. The peak moves later as the decay grows (epochs 23-29, 26-28,
30-32, 38-39 for 1e-4 to 2e-2), the learning rate after epoch 35 is at most 4% of its peak, and E014's train-val gap
still grows over epochs 30-40 as fast as the control's (+0.017 to +0.019). On validation E014 is level with E003's
DN (+0.0007 val AUC, Welch p = 0.46; val BCE 0.42623 against 0.42595), not above it.
Confirmation (q010, E019-E021, 2026-12-15; registered readout `analysis/i002_confirm_readout.py`, an independent
recomputation by the analyst, rigor review: accept with caveats), validation only, final weights, seeds 1-3:
- E019 (decay 2e-2, 120 epochs): inconclusive on removal against delay under its live-weights rule (final minus
  lowest val BCE +0.00396, peak minus final val AUC +0.00065, three-seed means). A post hoc EMA reading shows that
  the decline sets in late in the anneal and is not removed (Diagnosis, Confirmation).
- E020 (decay 4e-2): refuted, val BCE +0.01504 ± 0.00054 against E014, after repeated collapses (I003).
- E021 (decay 2e-2 with symmetry copies): refuted, no gain detected (val BCE +0.00070, Welch p 0.85).
- E019's registered rule chose E019 as the final configuration: val BCE 0.42072 ± 0.00327 and val AUC 0.88875 ±
  0.00183 against E014's 0.42623 ± 0.00081 and 0.88374 ± 0.00038. Paired by seed: −0.00551 ± 0.00365 (paired t
  p 0.12) and +0.00500 ± 0.00196 (paired t p 0.048), descriptive after two rounds of selection on these seeds; E019
  trains three times as long (120 against 40 epochs, 1.23-1.25 h against 0.41-0.50 h per seed). Its selection
  seeds lie 0.0057 above E003's DN on validation (0.88875, n 3, against 0.88307, n 5), a reading after selection,
  not a claim.
Final model (q011, E022, 2026-12-15; registered readout `analysis/i002_final_readout.py --validation`, copied into
E022's Results; analyst's diagnosis `analysis/i002_final_diagnosis.py`; rigor review: accept with caveats), validation
only, five fresh seeds (4-8), E019's configuration:
- Rule 1 supported: final-weights val BCE 0.42154 ± 0.00154 against the control's 0.46016 ± 0.00638 (bound 0.44739;
  every seed below the control's lowest, 0.45469), val AUC 0.88775 ± 0.00059 (floor 0.87100). The rule measures the
  decay and the longer training together, against a 40-epoch control of three other seeds, read unpaired.
- Rule 2 "120 epochs confirmed": val BCE −0.00470 against E014 (95% CI −0.00673 to −0.00266; Welch p 0.0013); E022
  trains three times as long (120 against 40 epochs; 1.27-1.32 against 0.41-0.50 active hours per seed).
- Rule 3 delay, read on the 1-epoch EMA, a rule added after the post hoc reading of E019: the EMA-1 peaks at epochs
  87-99 and by epoch 120 loses +0.00381, +0.00501, +0.00406, +0.00091 and +0.00380 val AUC (mean +0.00352, limit
  0.001) while its val BCE rises from its lowest by +0.00972, +0.01315, +0.01070, +0.00218 and +0.00966 (mean +0.00908,
  limit 0.005); no seed meets removal. The registered secondary rule on the live weights is inconclusive (+0.00266 and
  +0.00042), the masking E019 showed.
- Rule 4 keeps the 1-epoch EMA at its best val AUC (`ema1_best`): +0.00386, +0.00512, +0.00424, +0.00106 and +0.00395
  over the final weights (mean +0.00364). Seed 7 passes by 0.00006, about 0.9 of its paired-DeLong standard error.
- So I002 is mitigated, not resolved: decay 2e-2 with the longer anneal lowers the issue metric by 0.0386 against the
  control, and the kept checkpoint comes from before the decline that remains. The val-train gap remains: the
  fixed-weight BCE gap is +0.0372 at the final weights and +0.0174 at the kept EMA (readout 7b), against 0.0045-0.0063
  for E003's DN. The decline the EMA avoids is about three quarters ranking and one quarter calibration, and it is
  largest in the sparse regions of the input (E022, Analysis).
- One of the five fresh seeds (seed 7) collapsed transiently, I003's failure: a near-constant output after epoch 41
  (val AUC 0.50463), recovered at epoch 42, with 53% of hidden layer 4 and 66% of layer 5 dead at the end. Seeds 6
  and 8 lost val AUC for one epoch after loss spikes. Without seed 7 every rule gives the same outcome.
- Fresh seeds against the selection seeds (E019): final val AUC −0.00100 and the EMA's best −0.00212, an estimate of
  the winner's curse (for the EMA it also reflects 120 readouts against 63-74).
- On validation the kept checkpoint lies above E003's DN, +0.00832 val AUC (95% CI +0.00571 to +0.01093, Welch p
  8.0e-5), a reading after selection that the registered test evaluation decides (E022, Analysis).
Test (E022, registered, 2026-12-15; validation part committed as e99632f before the look, then one evaluation of
`ema1_best`; rigor review of the test claims: accept): the final model, the 1-epoch weight EMA kept at its best
validation AUC, reached test AUC 0.89171 ± 0.00182 over the five fresh seeds (0.89169, 0.89269, 0.89337, 0.88865,
0.89214; seed 7 included), 0.00032 ± 0.00018 above its val AUC. The comparisons with E003's DN, Table 1 and Suppl.
Table 3, with the registered disclosures, are in E022's Analysis; objective 2 is not claimed. What stays open: the
decline is delayed, not removed; the fixed-weight gap at the kept EMA (0.014-0.019) is still 2-4 times the DN's; the
fix is untested at the settings where the decline was largest (5x1024, lr 2e-3) and against a 120-epoch control at
decay 1e-4; and the configuration collapsed transiently in 1 of its 14 runs at decay 2e-2 (I003).

Does not carry over to BatchNorm (2026-12-17, rigor review of I003's final model, finding 5; E028, Analysis). With
BatchNorm before each SiLU and the same recipe and seeds (E028), the final weights end with a val BCE 0.03055 higher
than E022's (95% CI +0.02885 to +0.03224, paired by seed) and a val AUC 0.00667 lower; the live val AUC falls by
0.0105 from its peak at epochs 80-87 to epoch 120 (E022: under 0.001), and the 1-epoch EMA by 0.0173 from epochs
70-75. The kept EMA still avoids the decline (val AUC 0.89878 ± 0.00013). Followed as its own issue,
I006-batchnorm-mlp-memorizes-late-in-the-cosi; this issue's configuration and verdict stand.
