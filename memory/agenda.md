---
type: agenda
id: agenda
title: higgs agenda
updated: '2026-12-12'
---

## Objective
1. Reproduce Baldi, Sadowski & Whiteson (2014), Table 1, DN with complete features: test AUC 0.885 ± 0.002
   (benchmark `higgs_baldi2014:dn_all`; paper card `arxiv:1402.4735`).
2. Then beat their best network, the 6-layer DN at 0.893 (Suppl. Table 3, `higgs_baldi2014:dn6_all`), with
   selection on validation only and pre-registered test evaluations.

## Current best
- `baldi2014-dn-all-published` [21642f2c], the paper protocol trained to the published length under the authors'
  2014 stopping rule (E002, 2026-12-11), final weights at the stop (epochs 893 / 885): val AUC 0.8832 ± 0.0035
  (n=2: run:baldi2014-dn-all-published/21642f2c1e-s1 0.8807, -s2 0.8857), +0.0182 ± 0.0009 paired over epoch 200.
  Validation only: no test evaluation yet. The comparison with the published 0.885 ± 0.002 is a proxy (difference
  −0.0018, uncertainty about 0.003; rigor review accept with caveats). The final model E003 (5 seeds, registered
  test evaluation) decides it.

Reference points below the reproduction band (E001, I001):
- `baldi2014-dn-all-200` [e5ba4920], paper protocol, final checkpoint (200 epochs): val AUC 0.8650 ± 0.0027
  (n=2: run:baldi2014-dn-all-200/e5ba492053-s1 0.8631, -s2 0.8669). Pre-registered test (E001): 0.8654 ± 0.0029,
  against the published 0.885 ± 0.002.
- Same runs at the first MonitorBased trigger (`es_trigger`, epochs 67 and 92): val 0.8559 ± 0.0021, test
  0.8563 ± 0.0021. (E001 registered this as the released script's stopping point; it is not, see Open
  questions 1.)
- Diagnostics only, not models of the protocol: the 2-seed val ensemble reaches 0.8705; the weight average of the
  best and final checkpoints reaches 0.8682 (s1) and 0.8709 (s2), and it includes the val-selected `best`.
- Infrastructure: run:smoke/6a019940f9-s1 (pipeline check); run:calibrate/3ec2472cc5-s1 (3 epochs, 201k
  samples/s).

## In flight
- `queue/q005-i001-final-model.yaml` (E003, I001 step 5, final model) **finished** on 2026-12-13 at 01:52 UTC
  (started 2026-12-11 14:25 UTC at commit f19504a; seeds 3 and 4 in parallel, then seed 5 alone; 35.5 h wall
  clock, of which 5.0 h idle between seeds 3 and 5). All six runs completed without resumes, non-finite values or
  warnings; the continuations stopped by the 2014 rule at epochs 869 / 843 / 884. Validation part analyzed on
  2026-12-12 (record E003): five-seed val AUC at the protocol checkpoint 0.8831 ± 0.0018, paired gain over epoch
  200 +0.0177 ± 0.0014 (t 27.7, df 4, p = 1.0e-5), so **training length helps on validation** by the registered
  rule. No test evaluation yet. Rigor review of the validation part (2026-12-12): accept with caveats, fixes applied;
  the test evaluation may go ahead once this pre-test state is committed. Next: that commit, then the registered
  test evaluation and
  `python analysis/e003_test_readout.py` (the registered readout as code, written before any test look).
- E002 (q004, I001 step 3) finished on 2026-12-11 (seed 2 at 06:53 UTC, seed 1 at 07:00 UTC; both seeds in
  parallel for 13.8 h at about 140k samples/s each, 1.37x aggregate) and has been analyzed: both runs stopped by
  the 2014 rule at epochs 893 / 885, val AUC 0.8807 / 0.8857 (mean 0.8832 ± 0.0035), **Reproduced on
  validation** by its rule; result supported (record E002). I001 step 4 done on 2026-12-11 (rigor review: accept
  with caveats).
- E001 (q003) finished on 2026-12-10 and has been analyzed.

## Open issues
- I001-dn-complete-below-table-1 (high): the paper-protocol DN/complete is 0.020 test AUC below Table 1 after
  200 epochs (0.029 at the first MonitorBased trigger). The authors' README states that the published deep
  networks trained for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2); ours never reached the
  schedule's annealing phase and were still noisy at epoch 200. Training length is the leading candidate, on the
  authors' statement; how much it recovers is unknown (extrapolations of the noise term alone give 0.004-0.010
  and do not bound it). Data, split, AUC computation and val/test mismatch are ruled out; momentum form,
  initialization and the L2 convention (pylearn2 source) are ruled out as protocol differences. E001's result is
  inconclusive (the released script's actual rule was not run). Mitigated on validation on 2026-12-11: E002
  (training to the published length) gives val AUC 0.8832 ± 0.0035 (2 seeds), +0.0182 paired over epoch 200;
  seed 1 alone (0.8807) is below the 0.881 threshold. Fix workflow at step 5 (phase final): E003 is queued as
  q005; resolved only if its 5-seed test mean lies within 0.004 of 0.885.

## Next up
1. **I001-dn-complete-below-table-1, final model** (fix-issue step 5): run q005 (E003, seeds 3-5), then the
   pre-registered 5-seed test evaluation and the final report (step 6). If the test mean falls below 0.881, the
   cooldown probe (separates the step's fall from the extra epochs) and the cause-3 candidates come next.
   - The paper protocol for every later comparison is `configs/baldi2014/dn_all_published.yaml` (the 2014 rule).
     For work that keeps this schedule but is not the reproduction, 99% of the gain came by the lr floor (epoch
     541): a fixed ~550-epoch budget would save about 4.8 h per seed for about 0.0002 val AUC (E002).
2. Screening baseline `configs/screen/dn_all.yaml` (first 2.6M rows, ≤ 200 epochs at ~13 s, ≤ 45 min): the
   reference every screened idea is ranked against. It can run at any time.
3. Modern recipe `configs/modern/mlp_adamw.yaml` (5×512 SiLU, AdamW, cosine, batch 1024, 40 epochs).
   Hypothesis: modern optimization matches the paper's DN at a fraction of the cost. Cost unmeasured at this
   width (batch 1024 runs ~6x faster per sample than batch 100 for 4×300); calibrate with 1 epoch first.
4. `configs/baldi2014/dn6_all.yaml` (5 hidden layers, Suppl. Table 3: 0.893): the number to beat, on our own
   hardware and seeds. It waits for I001's final model, and it needs the 2014 rule too (a `dn6_all_published`
   config: the same stopping semantics, about 4.4 times E001's epochs).
5. Screening sweeps: dropout (the released code has dropout variants), width (300 → 512, 1024), depth (4 → 6,
   8), normalization and residual connections, learning-rate schedule and batch size with retuned learning
   rate.
6. Ensembles of seeds and architectures (`labmind ensemble` on stored validation scores): cheap once several
   runs exist. The two E001 seeds give a val ensemble of 0.8705, +0.0036 over the better seed.
7. Literature: papers citing 1402.4735 that report HIGGS (UCI) results above 0.893 and the techniques behind
   them (`labmind lit citations 1402.4735 --query "HIGGS AUC"`), each read into a paper card before it shapes
   an experiment.

## Open questions
1. **Stopping rule.**
   - *Corrected 2026-12-10:* the released script does not stop by epoch 200. With the pylearn2 of 2013-2014 it
     stops on the 200th epoch with a `MonitorBased` stop signal, and the authors' README states that the
     published deep networks trained for about 1000 epochs (card `arxiv:1402.4735`, Ambiguities 2). Our runs
     had 30 (s1) and 42 (s2) stop signals by epoch 200, so would have trained to at least epochs 370 and 358.
     With pylearn2 from April 2015 on, it stops at the first stop signal at least 200 epochs after the first
     trigger (no earlier than epochs 267 and 292 here). No pylearn2 version we read stops it at epoch 200.
   - Measured in E001: `MonitorBased(valid_objective, N=10)` first signals stop at epochs 67 and 92
     (`es_trigger`) because of noise in the validation loss. The L2 term was falling before both triggers: it rises over
     epochs 1-16/22, falls to 0.0167/0.0174 by epochs 126/142 and rises again to 0.0178/0.0190 at epoch 200. On the validation loss alone the first trigger comes at epochs 53 and 92.
   - Both checkpoints fall short of Table 1: test AUC 0.856 (first trigger) and 0.865 (200 epochs).
   - Still open: what training to the published length gives. `configs/baldi2014/dn_all_published.yaml` implements
     the authors' 2014 rule (E002, queued as q004). As implemented (countdown
     from epoch 1, deferred to 200), `dn_all.yaml` would stop at exactly epoch 200 in both seeds: the countdown
     stood at −9 and −20. A countdown reset at saturation would model only the paper text's reading and
     stop at epoch 210 at the earliest; I001's test uses the authors' 2014 rule (stop on the 200th MonitorBased
     stop signal) or a fixed budget instead.
2. **Discovery significance.** Ours (Asimov Z, 5% relative background uncertainty, ≥ 100 simulated background
   events) gives 4.86σ at val AUC 0.837, more than the paper's 3.7σ at 0.816 (NN) and close to its 5.0σ at
   0.885 (DN). Simple variants fit neither point. Do not compare σ values until the paper's definition is
   reconstructed (note in `benchmarks/higgs_baldi2014_significance.yaml`).
3. **Suppl. Table 3** (6-layer DN 0.893 etc.) gives no spread or run count: single run, mean or best of 5?
   Treat 0.893 as a point target; a claim to beat it needs a margin larger than our seed-to-seed spread.
4. Which 2.6M / 100k rows the authors tuned on (we use the first 2.6M training rows and the full validation
   split).

## Decision log
- 2026-12-09: Splits follow the UCI convention and the authors' code: train [0, 10M), val [10M, 10.5M), test
  [10.5M, 11M). The course notebook's split is available (`data.protocol: hackathon`) but not comparable.
- 2026-12-09: Model selection on validation only; test evaluations only through `python -m higgs.evaluate
  --reason`, recorded in the test ledger.
- 2026-12-09: Calibrated the paper protocol on this M5 (run:calibrate/3ec2472cc5-s1): 201k samples/s, 50 s per
  10M-row epoch, 2.8 h per 200-epoch seed. Full-protocol runs go to the human's queue.
- 2026-12-09: q003 uses `dn_all_200.yaml` (exactly 200 epochs, released-rule stop recorded with its weights)
  instead of `dn_all_released.yaml`, because the L2 term in the monitored objective may stop the released rule
  early and waste the night; one run answers both stopping rules. (Superseded 2026-12-10: both configs rest on
  a misreading of the released rule; see the 2026-12-10 correction below.)
- 2026-12-09: Screening protocol = first 2.6M training rows + full 500k validation split (`configs/screen/`):
  ranks ideas cheaply; winners are confirmed on the full protocol.
- 2026-12-09: Discovery significance stays a secondary metric, not compared with the paper, until its
  definition is reconstructed.
- 2026-12-10: E001 (q003) decided by its pre-registered rule: **Below** under both rules. The 2-seed mean test
  AUC is 0.8654 ± 0.0029 (200 epochs) and 0.8563 ± 0.0021 (released rule), against 0.885 ± 0.002, from exactly
  4 pre-registered test accesses. No stopping rule becomes the protocol, and dn6_all waits. Opened
  I001-dn-complete-below-table-1: models still noisy at epoch 200, share of the gap unknown; the released script
  matches our implementation in every visible setting; data, split and AUC computation ruled out. Rigor review:
  accept with caveats (2 seeds; verdict rests on the gap in published SDs, not on p-values). The rule's checks (stopping rule, L2, momentum form, initialization) come before
  any new idea.
- 2026-12-10: Correction found by the reference check of E001's report. The released script's stopping rule was
  misread as "at most 200 epochs": pylearn2's `Or` continues while any criterion says continue, and the
  2013-2014 `EpochCounter` counted only the calls made on MonitorBased stop epochs, so the script stopped on
  the 200th stop signal; the README says ~1000 epochs. E001's `es_trigger` is the first trigger, not the
  released rule. Code reading also settles the L2 convention (pylearn2 `coeff * T.sqr(W).sum()`, as ours).
  Training length to the published ~1000 epochs becomes I001's first test; the L2 arms are dropped. The E001
  record, I001, the paper card, the reports and the lesson
  `patience-10-early-stopping-fires-on-validation-noise` are corrected. Comments in `configs/base.yaml`,
  `configs/baldi2014/dn_all_released.yaml`, `dn_all_200.yaml`, `src/higgs/train.py` and CLAUDE.md still carry
  the misreading: the code comments go to the ml-engineer with I001's step 3, and the CLAUDE.md change waits
  for the user.
- 2026-12-10: I001 step 3 implemented (E002): `train.init_from`, the `pylearn2_2014` stopping rule, weight EMAs and
  `runtime.snapshot_every_epochs`, each off by default. Existing configs keep their hashes and their outputs (checked
  against the previous `train.py`). The misread comments in `configs/base.yaml`, `dn_all_released.yaml`,
  `dn_all_200.yaml` and `src/higgs/train.py` are corrected; the CLAUDE.md lines still wait for the user. Queue
  q004 written (2 seeds, 4.6-22.5 h sequential).
- 2026-12-10: CLAUDE.md corrected with the user's approval: the stopping-rule note (the authors' 2014 rule, ~1000
  epochs), the `dn_all_released`, `dn_all_200` and `dn_all_published` descriptions, and the checkpoint list
  (`post2015`, `ema<k>`).
- 2026-12-11: E002 (q004) decided by its pre-registered rule: **Reproduced on validation**. The 2-seed mean val
  AUC at the 2014-rule stop (epochs 893 / 885) is 0.8832 ± 0.0035 (0.8807 / 0.8857), +0.0182 over the same seeds
  at epoch 200 (paired DeLong z 76 and 79); no test evaluation. The gain came as the effective step annealed
  (99% by the lr floor at epoch 541) and is spread over every input region. Seed 1 alone is below 0.881, and
  the seed gap (+0.0050) is stable, not iterate noise. By the rule, next is I001's final model (at least 3 seeds,
  pre-registered test evaluation within 0.004 of 0.885), after fix-issue step 4 and the rigor review.
- 2026-12-11: I001 step 4 (selection): rigor review of E002 accepts the decision and the gain with caveats and
  limits the mechanism to "the gain tracked the step's decline; about a third was iterate noise" (no constant-step
  or cooldown arm). I001 moved to mitigated, phase final; `dn_all_published` becomes the protocol. E003 registered
  for step 5 (5 seeds: E002's two plus seeds 3-5 in q005; test rule within 0.004 of 0.885 with Welch reporting, a
  seeds-3-5 sensitivity readout and an F(4, 4) spread readout).
