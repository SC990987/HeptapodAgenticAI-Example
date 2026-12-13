---
type: agenda
id: agenda
title: higgs agenda
updated: '2026-12-13'
---

## Objective
1. Reproduce Baldi, Sadowski & Whiteson (2014), Table 1, DN with complete features: test AUC 0.885 ± 0.002
   (benchmark `higgs_baldi2014:dn_all`; paper card `arxiv:1402.4735`). Met on 2026-12-12: five-seed test AUC
   0.8836 ± 0.0019 (E003, I001).
2. Then beat their best network, the 6-layer DN at 0.893 (Suppl. Table 3, `higgs_baldi2014:dn6_all`), with
   selection on validation only and pre-registered test evaluations.

## Current best
- `baldi2014-dn-all-published` [21642f2c], the paper protocol trained to the published length under the authors'
  2014 stopping rule (E003, I001's final model, 2026-12-12), final weights at each seed's stop (epochs 843-893),
  five seeds (run:baldi2014-dn-all-published/21642f2c1e-s1 to -s5): val AUC 0.8831 ± 0.0018; pre-registered test
  AUC 0.8836 ± 0.0019 (0.8810, 0.8864, 0.8835, 0.8837, 0.8836). It reproduces Table 1 DN/complete: consistent with
  0.885 ± 0.002 (Welch t −1.12, df 7.98, p = 0.29; difference −0.0014, 95% CI [−0.0042, +0.0015]) and equivalent
  within ±0.004 (90% CI [−0.00369, +0.00091]; the margin is 0.0003). Rigor review: accept with caveats (E003,
  Analysis). Checkpoints: `runs/baldi2014-dn-all-published/21642f2c1e-sN/checkpoints/last.pt`.

Reference points below the reproduction (E001, E003, I001):
- `baldi2014-dn-all-200` [e5ba4920], paper protocol stopped at epoch 200: val AUC 0.8654 ± 0.0018 (n=5:
  run:baldi2014-dn-all-200/e5ba492053-s1 to -s5). Pre-registered test, seeds 1-2 only (E001): 0.8654 ± 0.0029.
- Same runs at the first MonitorBased trigger (`es_trigger`, epochs 62-92): val 0.8553 ± 0.0023 (n=5); test,
  seeds 1-2 only (E001): 0.8563 ± 0.0021.
- Post-April-2015 pylearn2 reading of the released script (stops at epochs 337-448): val 0.8806 ± 0.0020 (n=5;
  information only, E003).
- Diagnostics only, not models of the protocol: the five-seed score ensemble at the stop reaches val 0.88707,
  +0.0013 over its best member (E003); the 2-seed ensemble at epoch 200 reached 0.8705 (E001).
- Infrastructure: run:smoke/6a019940f9-s1 (pipeline check); run:calibrate/3ec2472cc5-s1 (3 epochs, 201k
  samples/s).

## In flight
- q006-modern-screen (E006-E010; 12 runs, seeds 1-2 per arm; written and checked 2026-12-13, not started yet):
  about 7.4 h alone, about 8.9 h beside q007. When it finishes, apply each record's rule to `eval/val.json` (the
  final weights; not `labmind compare`'s "best" column; "early_stopping" at the last epoch is not an early stop),
  plot val AUC against active hours across the arms, then Next up 1.
- q007-dn6-published (E004, and E005 on its snapshots; seeds 1-5, one entry per seed; written and checked
  2026-12-13, not started yet): 13.9-14.8 h per seed alone, 70-74 h for the five in a row, about 3.9 h more while
  q006 runs beside it. While it runs, write `analysis/e005_probe_validation.py` to E005's registered text and
  check the code on E003's snapshots (a code check, not evidence). When it finishes: E004's validation part
  (`python analysis/e004_test_readout.py --validation`), the rigor review, the readout committed as it stands,
  then the registered test evaluation (E004, Setup), then E005.
- Finished and analyzed: q005 (E003) on 2026-12-12 at 19:52 CST, with the registered test evaluation at 21:14 CST,
  5 s after the pre-test commit 2d3b217; q004 (E002) on 2026-12-11; q003 (E001) on 2026-12-10.

## Open issues
- None open. I001-dn-complete-below-table-1 was resolved on 2026-12-12 (E003, pre-registered test evaluation;
  report `reports/I001-dn-complete-below-table-1/`).

## Next up
1. When q006 finishes (`/analyze`): apply the rules of E006-E010. The best configuration by 2-seed mean val AUC,
   with every direction that passes its rule, is the base of the next modern batch: combine the passing
   directions (for example depth with length), move the learning rate if E007 says so, and confirm the leader
   with 5 seeds before any test look. Plot val AUC against active hours across the arms to choose where the
   compute goes on the way to 0.893.
2. Literature, which needs no GPU and can run while the queues train (`/research`): papers citing 1402.4735 that
   report HIGGS (UCI) results above 0.893 and the techniques behind them (`labmind lit citations 1402.4735
   --query "HIGGS AUC"`), each read into a paper card before it shapes an experiment.
3. Directions left for the modern family, at full data: residual connections and normalization (for deeper
   networks), dropout and weight decay once the networks are large, batch size with a retuned learning rate, the
   schedule's shape (linear decay or warmup-stable-decay; cards `arxiv:2310.07831`, `arxiv:2405.18392`), weight
   EMA.
4. Ensembles of seeds and architectures (`labmind ensemble` on stored validation scores). Five annealed DN seeds
   gain only +0.0013 on validation over the best member (E003): a small lever, not a route to 0.893.
5. Optional mechanism probe (no longer needed for I001): a cooldown of the step from epoch 200 would separate the
   step's fall from the extra epochs (`arxiv:2405.18392`; 0.3-0.7 h per seed).
6. For any work that keeps the paper's SGD schedule without being a reproduction: 99% of the gain came by epochs
   537-580 (E003), so a fixed ~600-epoch budget saves 4-5 h per seed at full fidelity. Ranking ideas at 200 epochs
   of the 2.6M-row screen (`configs/screen/dn_all.yaml`) is superseded (Decision log, 2026-12-13).

## Open questions
1. **Stopping rule.** Resolved 2026-12-12: the authors' 2014 rule (stop on the 200th MonitorBased stop signal,
   epochs 843-893 here) reproduces Table 1 DN/complete on test (E003; I001 resolved). The history (the 2026-12-10
   correction of how the released script stops, the first trigger at epochs 62-92 on validation noise, the
   epoch-200 shortfall) is in I001, E001-E003, the Decision log and the lessons
   `patience-10-early-stopping-fires-on-validation-noise` and
   `deferred-early-stopping-countdown-stops-at-min-epochs`.
2. **Discovery significance.** Ours (Asimov Z, 5% relative background uncertainty, ≥ 100 simulated background
   events) gives 4.86σ at val AUC 0.837, more than the paper's 3.7σ at 0.816 (NN) and close to its 5.0σ at
   0.885 (DN). Simple variants fit neither point. Do not compare σ values until the paper's definition is
   reconstructed (note in `benchmarks/higgs_baldi2014_significance.yaml`).
3. **Suppl. Table 3** (6-layer DN 0.893 etc.) gives no spread or run count: single run, mean or best of 5?
   Treat 0.893 as a point target; a claim to beat it needs a margin larger than our seed-to-seed spread. E004
   measures our 6-layer DN under the 2014 rule with five seeds and its spread (registered test rule).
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
- 2026-12-12: E003 (q005) validation part decided by its registered rule: training length helps. Five seeds at the
  2014-rule stop (epochs 843-893): val 0.8831 ± 0.0018, a paired gain of +0.0177 ± 0.0014 over each seed's epoch-200
  weights (t 27.7, df 4, p = 1.0e-5); seeds 3-5 alone +0.0173. Rigor review: accept with caveats. The code split
  (seeds 1-2's epochs 1-200 at b9f1fdf, seeds 3-5's at f19504a) is ruled out by `analysis/e003_codepath_check.py`.
  The pre-test state (readout code with the registered disclosures verbatim, the validation part) was committed as
  2d3b217 with the user's approval, 5 s before the test evaluation.
- 2026-12-12: E003 registered test evaluation, run once (ledger: 9 test accesses). Five-seed test AUC 0.8836 ±
  0.0019: Reproduced by the registered rule, consistent with Table 1's 0.885 ± 0.002 (Welch p = 0.29) and equivalent
  within ±0.004 (90% CI [−0.00369, +0.00091], margin 0.0003). Rigor review: accept with caveats (E003, Analysis).
  I001 resolved; the lesson `reproduction-stopped-before-lr-anneal-falls-short` is validated in this setting (not
  promoted). Objective 1 is met; objective 2 (beat 0.893) starts from `dn6_all` under the 2014 rule.
- 2026-12-12: Memory consolidation (/consolidate), with a rigor review and a reference check. Validated on
  five-seed checks of the run records (`analysis/consolidation_checks.py`, read-only):
  `patience-10-early-stopping-fires-on-validation-noise` (first triggers at epochs 62-92, 0.009-0.012 val AUC below
  epoch 200, the L2 term falling before every trigger), `deferred-early-stopping-countdown-stops-at-min-epochs`
  (countdown −6 to −26 at epoch 200 in all five seeds) and `device-resident-data-randperm` (a full-scale rerun and a
  mid-epoch resume on MPS, both bit-identical). `late-checkpoint-weight-average-probes-sgd-noise-floor` stays
  supported: its registered probe prediction failed in one of three seeds (+0.00091 against +0.001;
  `analysis/consolidation_probe.py`), and "beats both checkpoints" also held in the annealed state; its Status
  section says how to validate it on `dn6_all`. `batch-100-sgd-is-overhead-bound-on-apple-m5` stays supported (the
  batch-1024 figure rests on one synthetic benchmark). Promoted to global memory (`~/.labmind/memory`): those three
  validated general lessons plus `pyyaml-reads-1e-3-as-a-string`, and the technique note
  `annealing-or-iterate-averaging-for-a-noisy-final-sgd-iterate` with its eight general paper cards, after the
  reference checker's PASS. That check corrected a claim made in the technique note, the I001 record and the card
  `arxiv:2405.18392`: annealing beat averaging only in LLM pre-training (arxiv:2405.18392), while in image
  classification and LSTM language modelling averaging matched or beat it (arxiv:1803.05407, arxiv:2411.18704,
  arxiv:1708.02182). The I001 report passed a full re-check (11 citations). CLAUDE.md edits applied with the user's
  approval on 2026-12-13: queue splitting across terminals, committing a registered test readout before the test
  look, card BibTeX venues, reference checks for technique notes, current costs, and the resolved stopping-rule
  note.
- 2026-12-13: Next batch planned (/next). The user agreed that the 6-layer DN may run past the one-night queue
  limit (TASK, Constraints). Re-ranked by expected gain per compute: the modern family first, at full data, with
  the 6-layer DN beside it as the measured target. Timings (synthetic: `analysis/bench_modern_throughput.py`,
  `analysis/bench_contention.py`; real one-epoch runs `calibrate/*` agreed within 6%): batch 1024 is
  compute-bound from width 512 up (5x512 359k samples/s, 8x512 208k, 5x1024 93k), 4x300 trains 5.7x faster at
  batch 1024 than at batch 100, and a batch-100 and a batch-1024 process sharing the GPU keep 56% and 83% of their
  solo speeds. Ranking ideas on the 2.6M-row screen (`configs/screen/dn_all.yaml`) is superseded: it keeps the
  paper's per-step decay and the patience-10 stop, so at 200 epochs (about 5.2M steps, the learning rate still
  about a third of its start) it ranks models before the anneal, the failure I001 found. Registered before any
  run: E004 (6-layer DN under the 2014 rule, five seeds; test rule within 0.004 of 0.893 with a one-sample t,
  readout as code in `analysis/e004_test_readout.py`; its validation rule amended the same day, before any run,
  to name a significant loss), E005 (the probe lesson's validation rule on E004's snapshots) and E006-E010 (the
  modern screen: control 5x512 AdamW with a cosine schedule over 40 epochs; learning rate 1e-3 and 4e-3; 8x512;
  120 epochs; 5x1024 at 1e-3). Queues q006 (7.4 h alone) and q007 (70-74 h alone), for two terminals.
  CLAUDE.md's cost notes do not carry these numbers yet (next /consolidate).
