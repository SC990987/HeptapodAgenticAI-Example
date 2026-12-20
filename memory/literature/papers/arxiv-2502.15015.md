---
type: paper
id: arxiv:2502.15015
title: 'Accelerating Neural Network Training: An Analysis of the AlgoPerf Competition'
authors:
- Priya Kasimbeg
- Frank Schneider
- Runa Eschenhagen
- Juhan Bae
- Chandramouli Shama Sastry
- Mark Saroufim
- Boyuan Feng
- Less Wright
- Edward Z. Yang
- Zachary Nado
- Sourabh Medapati
- Philipp Hennig
- Michael Rabbat
- George E. Dahl
year: 2025
venue: International Conference on Learning Representations (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2502.15015v1
code: null
datasets: [Criteo 1TB, fastMRI, ImageNet, LibriSpeech, OGBG-MolPCBA, WMT]
tags: [optimizer, benchmarking, shampoo, schedule-free, criteo, weight-averaging,
  research-2026-12-19]
relevance: low
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG, stat.ML]
source_sha256: 4cf035a2ccf7fe5914d29cf03909140c67a73ba31ce7083b1bba1ec8942640f8
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): The goal of the AlgoPerf: Training Algorithms competition is to evaluate practical speed-ups in neural network training achieved solely by improving the underlying training algorithms. In the external tuning ruleset, submissions must provide workload-agnostic hyperparameter search spaces, while in the self-tuning ruleset they must be completely hyperparameter-free. In both rulesets, submissions are compared on time-to-result across multiple deep learning workloads, training on fixed hardware. This paper presents the inaugural AlgoPerf competition's results, which drew 18 diverse submissions from 10 teams. Our investigation reveals several key findings: (1) The winning submission in the external tuning ruleset, using Distributed Shampoo, demonstrates the effectiveness of non-diagonal preconditioning over popular methods like Adam, even when compared on wall-clock runtime. (2) The winning submission in the self-tuning ruleset, based on the Schedule Free AdamW algorithm, demonstrates a new level of effectiveness for completely hyperparameter-free training algorithms. (3) The top-scoring submissions were surprisingly robust to workload changes. We also discuss the engineering challenges encountered in ensuring a fair comparison between different training algorithms. These results highlight both the significant progress so far, and the considerable room for further improvements.

Results of the first AlgoPerf competition: 18 training algorithms timed to a fixed validation target on eight
workloads on fixed hardware, including a click-through-rate model on Criteo 1TB (DLRM-small, cross-entropy target).
Distributed Shampoo won the tuned ruleset at about 28% faster training than a tuned NAdamW baseline on average;
Schedule-Free AdamW won the hyperparameter-free ruleset at about 8% faster than its baseline; the two LAWA
(weight-averaging) submissions scored below the baseline. On Criteo 1TB, Shampoo reached the target in 0.65 of the
budget against 0.94 for the baseline. For HIGGS: the evidence on optimizers is time-to-target, a modest constant
factor; it supports no expectation of a higher final AUC. Read 2026-12-19: Abstract, Introduction (findings), Secs.
Summary of benchmarking methodology, Results, Per-workload runtimes; Tables `tab:workloads`, `tab:runtimes`.

## Claims
- **Non-diagonal preconditioning wins the tuned ruleset.** "this submission achieved on average a $\approx\!\!28\%$
  faster model training compared to the baseline, which used \nadamw" (Introduction, l.827; Sec. Results, l.1031).
  *Shown* (Fig. `fig:perf_profiles`; median of five studies per workload).
- **Schedule-free AdamW wins the self-tuning ruleset.** "the only entry surpassing the baseline, providing
  $\approx\!\!8\%$ faster average training" and "$\approx\!\!10\%$ faster than the \emph{external} tuning baseline
  across the seven base benchmark \wls both algorithms trained successfully" (Introduction, l.828-829). *Shown*.
- **Weight-averaging submissions lost.** External-tuning scores: LAWA Queue 0.3699 and LAWA EMA 0.3384 against the
  baseline 0.5707 and the winner 0.7784 (leaderboard, Fig. `fig:perf_profiles`(a)). *Shown*; time-to-target, not final
  quality.
- **Winners won by reliability.** "The winning submissions in both rulesets excelled by reliably training most \wls
  rather than being the fastest on every one" (Sec. Per-workload runtimes, l.952-1037). *Shown*.

## Methods and algorithms
Each workload fixes dataset, model, loss, validation target and runtime budget; a submission may change only the
update rule, optimizer state and schedule, data selection and batch size. External tuning: five quasirandom
hyperparameter trials per study, five studies with different seeds, the workload score is the median over studies of
the fastest trial's time to target. Self-tuning: one trial per study, three times the budget. Benchmark score: area
under the performance profile (Sec. Summary of benchmarking methodology, l.838-879).

## Mathematical formulations
None needed here.

## Architecture
Workload models (Table `tab:workloads`): DLRM-small on Criteo 1TB (target cross-entropy 0.123735, budget 7,703 s), U-Net
on fastMRI, ResNet-50 and ViT on ImageNet, Conformer and DeepSpeech on LibriSpeech, GNN on OGBG, Transformer on WMT.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| hardware | fixed for all submissions (not read in detail) | stated |
| tuning | external: 5 trials x 5 studies; self-tuning: 1 trial x 5 studies, 3x budget | stated |
| score per workload | median over five studies (seed per study for model and data initialization) | stated |
| submission hyperparameters | per submission, in App. Submission details (not read) | unknown here |

## Published results
External tuning leaderboard (Fig. `fig:perf_profiles`(a)): Distributed Shampoo 0.7784, Schedule-Free AdamW 0.7077,
Generalized Adam 0.6383, Cyclic LR 0.6301, NAdamP 0.5909, baseline 0.5707, Amos 0.4918, CASPR Adaptive 0.4722, LAWA
Queue 0.3699, LAWA EMA 0.3384. Self-tuning: Schedule-Free AdamW 0.8542, baseline 0.8194. Criteo 1TB base workload,
runtime as a fraction of the external-tuning budget (Table `tab:runtimes`): external tuning, Distributed Shampoo 0.65,
Schedule-Free AdamW 0.67, Cyclic LR 0.67, NAdamP 0.80, baseline 0.94; self-tuning, Schedule-Free AdamW 0.75, baseline
0.75. Not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. Scores are times to a fixed target, not the best achievable validation metric; an algorithm that is faster to the
   target need not end higher with more time, which is what this project's final AUC depends on.
2. The Criteo workload is a click-log model with large embedding tables trained for about one pass; HIGGS is 28 dense
   features trained for 40 epochs. Only the order of magnitude of speed-ups transfers.

## Ideas to test
- **Not recommended for a higher final AUC:** the documented gains are 8-28% less time to a target, the same order as
  card arxiv:2509.02046's 1.1-1.4x. Schedule-free AdamW would remove the fitted cosine schedule but the project's
  schedule is already fixed per run and read at the kept EMA. Recorded here for the comparison with optimizer
  candidates (card arxiv:2509.02046, Ideas).

## Citation

```bibtex
@Article{Kasimbeg2025AcceleratingNN,
 author = {Priya Kasimbeg and Frank Schneider and Runa Eschenhagen and Juhan Bae and C. Sastry and Mark Saroufim and Boyuan Feng and Less Wright and E. Yang and Zachary Nado and Sourabh Medapati and Philipp Hennig and Michael G. Rabbat and G. Dahl},
 booktitle = {International Conference on Learning Representations},
 journal = {ArXiv},
 title = {Accelerating Neural Network Training: An Analysis of the AlgoPerf Competition},
 volume = {abs/2502.15015},
 year = {2025}
}
```
