---
type: experiment
id: E003-final-model-paper-protocol-dn-trained-to
title: 'Final model: paper-protocol DN trained to the published length, 5 seeds, pre-registered
  test evaluation'
status: queued
result: pending
hypothesis: 'The paper-protocol DN/complete trained to the published length under
  the authors'' 2014 pylearn2 stopping rule reproduces Table 1: the 5-seed mean test
  AUC at the protocol checkpoint lies within 0.004 of 0.885'
stage: final
baseline: E002-train-the-paper-protocol-dn-to-the-publi
runs: []
queue: queue/q005-i001-final-model.yaml
sources: ['arxiv:1402.4735', I001-dn-complete-below-table-1]
tags: [reproduction, baldi2014, final-model, I001]
date: '2026-12-11'
---

## Hypothesis and prediction
I001's leading cause, training length, is supported on validation by E002 (2 seeds, 2026-12-11): val AUC
0.8832 ± 0.0035 at the 2014-rule stop, a paired gain of +0.0182 ± 0.0009 over epoch 200 (rigor review: accept
with caveats). Table 1 reports the DN on complete features as 0.885 ± 0.002 over five initializations (card
`arxiv:1402.4735`). This experiment measures the protocol on the test split with five seeds and re-measures the
gain on validation with five.

Prediction: the five-seed mean test AUC lies within 0.004 of 0.885. In E001 the test AUC exceeded validation by
0.0003-0.0006, and E002's two seeds stand at 0.8807 and 0.8857 on validation; seeds 3-5 are unknown.

Decision rule, fixed 2026-12-11 before any run of seeds 3-5 and before any test evaluation of this protocol
(rigor review of 2026-12-11, conditions E).

Protocol checkpoint: the final weights at the 200th MonitorBased stop signal on `valid_objective` (the authors'
2014 rule), or at epoch 1000 if the cap comes first. Read `eval/val.json` / `summary.final_val_auc` and the test
evaluation of `--checkpoint final`, never `labmind compare`'s "best" column or `summary.best`. The five runs are
`baldi2014-dn-all-published/21642f2c1e-s1` to `-s5` (seeds 1 and 2 are E002's runs, counted here).

Primary rule (test split; decides I001's resolution):
- One evaluation, after all five runs have finished, whatever the validation outcome, with explicit run ids
  (Setup). Reason: "E003 (I001 final model): pre-registered 5-seed test evaluation of the paper-protocol DN
  trained to the published length against Table 1 DN/complete (0.885 +- 0.002)".
- **Reproduced** if the five-seed mean test AUC lies within 0.004 of 0.885 (0.881 to 0.889): I001 resolved.
- **Below 0.881:** not reproduced. I001 stays mitigated with the residual recorded; next, the cooldown probe
  (which separates the step's fall from the extra epochs) and the remaining candidates of cause 3 (precision, the
  data file of the published runs, the edited script copies).
- **Above 0.889:** check the split and the protocol before believing it (E001's rule); no reproduction claim
  until checked.
- Reporting rules, binding on the wording of any claim:
  - Always report Welch's t, df, p and the 95% CI of the difference against 0.885 ± 0.002 (n = 5); the published
    SD is given to one significant figure.
  - Say "consistent with the published result" only if the difference is within 0.004 and Welch p >= 0.05.
    Within 0.004 but p < 0.05: "within the pre-registered tolerance but significantly below (or above) the
    published value (p = ..., n = 5)".
  - Say "equivalent within ±0.004" only if the 90% CI of the difference lies inside ±0.004.
- Sensitivity readout: the same tolerance on seeds 3-5 alone, which were run after the decision that started
  this experiment. If the five-seed mean is within tolerance and seeds 3-5 alone are not, report "within
  tolerance with all five seeds, not with the three run after the decision".
- Seed spread, descriptive and not a gate: the five-seed test SD with its 95% CI and a one-sided F(4, 4) test
  against 0.002 (power about 0.25 for the 1.75-fold SD ratio seen with two seeds). Say "larger spread than
  published" only if p < 0.05, otherwise "not distinguishable with 5 seeds".

Validation rule (re-measures E002's two-seed evidence that the fix helps):
- The five-seed mean val AUC at the protocol checkpoint, and the paired gain over each seed's own epoch-200
  checkpoint (`baldi2014-dn-all-200/e5ba492053-s1` to `-s5`, `eval/val.json`): per-seed DeLong and a paired t
  (df 4). Training length helps on validation if the mean paired gain exceeds 0.0054 with paired p < 0.05.
  Report the five-seed val mean against 0.881 (one-sample t) as a description.

Not evaluated on the test split: the EMA, `post2015`, `best` and `es_trigger` checkpoints, and the epoch-200
stage runs `baldi2014-dn-all-200/e5ba492053-s3` to `-s5`. Never pass an experiment name (`baldi2014-dn-all-200`,
`baldi2014-dn-all-published`) to `higgs.evaluate`: a name resolves to every run in its folder.

Disclosed with the result:
- Test history: E001 evaluated seeds 1-2's epoch-200 and first-trigger weights on the test split (4 ledger
  entries, 2026-12-10). The protocol changed to `dn_all_published` after that look; the reason is the protocol
  itself (README l.10 and the pylearn2 source, card Ambiguities 2), and every selection used validation only.
  This evaluation adds 5 entries (9 in all).
- Go/no-go conditioning: this experiment exists because seeds 1-2 passed 0.881 on validation, and test tracks
  validation closely, so the expected five-seed test mean is biased upward by about +0.0001 to +0.0006 if the true
  mean is 0.882-0.885 (up to +0.0011 at 0.880) (rigor review); the sensitivity readout addresses it.
- With any Table 1 claim: 279,901 parameters as in the paper; single networks, no ensembling and no EMA in the
  primary result; 885-893 epochs in E002 against the README's ~1000 (at the lr floor val AUC rose about +0.00005
  per 100 epochs); MPS float32, while the paper does not state its precision; and the protocol differences that
  remain: precision, the unknown data file of the published runs, the published runs not being the released
  scripts unchanged (card Ambiguities 8-10), and the 2014 rule against the README's "full 1000 epochs".

## Setup
- Config: `configs/baldi2014/dn_all_published.yaml` with `train.init_from=runs/baldi2014-dn-all-200/e5ba492053-s{seed}`
  (hash 21642f2c1e). Each seed trains epochs 1-200 as `configs/baldi2014/dn_all_200.yaml` (hash e5ba492053) and
  then continues under the 2014 rule, as E002's seeds 1-2 did. A continuation equals an uninterrupted run of its
  seed: E002's `epoch_0200.pt` equals the epoch-200 run's `last.pt` in weights, momentum buffers and RNG, and only
  stopping, length, EMA and runtime keys differ (rigor review 2026-12-11).
- Seeds 1-5. Seeds 1 and 2 are E002's runs (finished 2026-12-11 at commit 74ec760). Seeds 3-5 run in queue
  `queue/q005-i001-final-model.yaml`: for each seed the `dn_all_200` stage, then its continuation (entries 0-1
  seed 3, 2-3 seed 4, 4-5 seed 5).
- Training path frozen: seeds 3-5 must run at a commit whose `src/higgs`, `configs` and `labmind.yaml` match
  74ec760 (`git diff 74ec760 -- src configs labmind.yaml` empty, `pytest` passing; checked 2026-12-11). A
  continuation refuses an unfinished source, so a misordered queue fails loudly.
- Full fidelity: train rows [0, 10M), validation [10M, 10.5M), test [10.5M, 11M); MPS, float32.
- Test command, after all five runs have finished:
  `python -m higgs.evaluate baldi2014-dn-all-published/21642f2c1e-s1 baldi2014-dn-all-published/21642f2c1e-s2
  baldi2014-dn-all-published/21642f2c1e-s3 baldi2014-dn-all-published/21642f2c1e-s4
  baldi2014-dn-all-published/21642f2c1e-s5 --split test --checkpoint final --reason "<the reason above>"`.
- Compute: per new seed about 2.75 h for epochs 1-200 and about 9.5 h for a continuation of about 690 epochs at
  E001's 49.6 s per epoch, about 12.3 h in all; seeds 3-5 one after the other about 37 h. Two processes in
  parallel ran at 1.37 times the aggregate throughput of one (72 s per epoch each, E002): seeds 3 and 4 in
  parallel take about 17.8 h, then seed 5 about 12.3 h, about 30 h in all. Three parallel processes have not
  been measured.

## Results

## Analysis

## Follow-ups
