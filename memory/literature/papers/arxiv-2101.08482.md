---
type: paper
id: arxiv:2101.08482
title: Exponential Moving Average Normalization for Self-supervised and Semi-supervised
  Learning
authors: [Zhaowei Cai, Avinash Ravichandran, Subhransu Maji, Charless Fowlkes, Zhuowen
    Tu, Stefano Soatto]
year: 2021
venue: CVPR 2021
doi: null
url: https://arxiv.org/abs/2101.08482v2
code: https://github.com/amazon-research/exponential-moving-average-normalization
datasets: [ImageNet]
tags: [batchnorm, ema, weight-averaging, mean-teacher, normalization]
relevance: medium
status: read
ingested: '2026-12-17'
version: v2
categories: [cs.LG, cs.AI, cs.CV]
source_sha256: b7b2a0164697e05318ff306478e2047638474fc14ab1693065c7a5f56ff5a014
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): We present a plug-in replacement for batch normalization (BN) called exponential moving average normalization (EMAN), which improves the performance of existing student-teacher based self- and semi-supervised learning techniques. Unlike the standard BN, where the statistics are computed within each batch, EMAN, used in the teacher, updates its statistics by exponential moving average from the BN statistics of the student. This design reduces the intrinsic cross-sample dependency of BN and enhances the generalization of the teacher. EMAN improves strong baselines for self-supervised learning by 4-6/1-2 points and semi-supervised learning by about 7/2 points, when 1%/10% supervised labels are available on ImageNet. These improvements are consistent across methods, network architectures, training duration, and datasets, demonstrating the general effectiveness of this technique. The code is available at https://github.com/amazon-research/exponential-moving-average-normalization.

In an EMA teacher (Mean Teacher, FixMatch, MoCo, BYOL), EMAN normalizes the teacher with an EMA of the student's
BatchNorm running statistics, updated with the same momentum as the weights. In this setting the teacher runs in
inference mode (Alg. `alg:eman`), and on ImageNet it beats batch-statistic BN in the teacher. For I005 it is the
published form of candidate 2, an EMA of the BatchNorm buffers kept alongside the weights. Its ablation also
includes the configuration of I005's old code ("student PN": the EMA weights normalized by the student's own
running statistics). It does not compare either with statistics recomputed for the teacher's weights. Read for I005
(2026-12-17): Sec. Preliminaries, Sec. Exponential Moving Average Normalization, Sec. The Effect of EMAN,
Sec. Ablation Studies, App. FixMatch.

## Claims
- **Averaged weights and live statistics do not match.** "there is a possible mismatch between the model parameters
  $\theta'$ and batch-wise BN statistics ($\mu_\mathcal{B}$ and $\sigma_\mathcal{B}^2$) in the teacher model. The
  former is averaged from the student parameters of previous iterations, but the latter is instantly collected at
  current iteration, and the former is not optimized for the latter." (Sec. Exponential Moving Average
  Normalization, source.tex l.222-288). *Argued*.
- **EMAN.** "$\mu'$ and $\sigma'^2$ are also exponentially moving averaged from the student $\mu$ and $\sigma^2$, in
  the same way of (\ref{equ:ema update})", and the authors state "there is no mismatch between the model parameters
  ($\theta'$) and its normalization factors ($\mu'$ and $\sigma'^2$)" (same section, Eq. `equ:eman update`). The
  pseudocode averages the student's buffers with the same `momentum` as its parameters (Alg. `alg:eman`). The "no
  mismatch" is *asserted*, not measured against statistics recomputed for $\theta'$.
- **Gain over BN in the teacher.** "By simply changing the standard BN to the proposed EMAN in the teacher model,
  significant boosts are available in all FixMatch/MoCo/BYOL, e.g. roughly 10/6/7 points." (Sec. The Effect of EMAN,
  l.372, describing the training curves of Fig. `fig:ablation`). The final accuracies in Table `tab:norm` and Table
  `tab:ablation` (10% labels): BN/BN 58.9, 52.5, 52.0 against BN/EMAN 69.2, 55.8, 56.2 (FixMatch, MoCo, BYOL), that is
  +10.3, +3.3, +4.2. *Shown*, single numbers.
- **The statistics' momentum must match the weights'.** "When $m=0.99999$, the statistics are updated much slower,
  and both MoCo and FixMatch have much worse performances. These have shown that the normalization statistics should
  well aligned with the parameters to ensure stable performance." (Sec. EMAN Momentum, l.610-612; Table
  `tab:ablation`). *Shown*.
- **Copying the student's statistics (I005's old code).** "The second design is to simply copy the proxy statistics
  from the student, by setting $m=0$ in (\ref{equ:eman update})"; "When using the default BN momentum $\alpha=0.9$,
  both designs usually lead to worse performance than EMAN. By setting $\alpha=0.999$ to have better aligned
  statistics with the parameters, better results are available, and the ``student PN'' achieved very close
  performances to EMAN." (Sec. Other EMAN-similar Designs, l.612-618; Table `tab:ablation`). *Shown*. These are
  training outcomes: the teacher's normalization shapes the pseudo-labels or targets the student learns from.
- **Batch-independent normalizers in the EMA teacher.** Group and instance normalization "all lead to inferior
  performances" (Sec. The Effect of EMAN; Table `tab:norm`). *Shown*.
- **Batch statistics at inference.** "it is not desirable to use the batch-wise statistics [...] since the output of
  an input should be deterministic and not dependent on other inputs in the same batch." (Sec. Batch Normalization,
  l.188-222). *Stated*.
- **EMA model for inference.** For the baseline FixMatch, "we can collect its EMA updated model (both model
  parameters and BN statistics) during training for the purpose of inference only." (App. FixMatch, l.640-669).

## Methods and algorithms
The teacher's weights follow $\theta' := m\theta' + (1-m)\theta$ (Eq. `equ:ema update`, $m$ = 0.999). The teacher
normalizes with $\hat{x} = \gamma\frac{x-\mu'}{\sqrt{\sigma'^2+\epsilon}}+\beta$, where $\mu', \sigma'^2$ follow the
same EMA of the student's running statistics $\mu, \sigma^2$ (Eqs. `equ:eman forward`, `equ:eman update`). The
student keeps standard BN, with running statistics $\mu := \alpha\mu + (1-\alpha)\mu_\mathcal{B}$, $\alpha$ = 0.9 by
default (Eq. `equ:momentum stat update`).

## Mathematical formulations
See Methods; Eqs. `equ:ema update`, `equ:eman forward`, `equ:eman update`, `equ:momentum stat update` (Sec.
Preliminaries; Sec. Exponential Moving Average Normalization).

## Architecture
ResNet-50, and a 2x-wide ResNet-50 for some self-supervised rows (Table `tab:linear and finetune` caption).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | ImageNet, "$\sim$1.28 million images for training and 50K images for validation" (Sec. Experiments, l.346) | stated |
| ablation runs | FixMatch with 10% labels; MoCo and BYOL "evaluated by linear classification [...] on 10\% labeled data"; 100/100/50 epochs; FixMatch lr divided by 10 at epochs 60 and 80, MoCo/BYOL cosine; 5-epoch linear warm-up (Sec. The Effect of EMAN; Sec. Ablation Studies, l.608) | stated |
| FixMatch | 64 labeled and 320 unlabeled images per batch; loss weights 1.0 / 10.0; EMA momentum $m=0.999$ (App. FixMatch) | stated |
| student BN momentum | $\alpha$ = 0.9 by default (Sec. Batch Normalization) | stated |
| network read for the FixMatch numbers | teacher or student not stated in the text read | unknown |
| runs per ablation cell | not stated | unknown |

## Published results
Table `tab:ablation` (ImageNet; FixMatch top-1 with 10% labels; MoCo and BYOL linear classification on 10% labels;
single numbers, no uncertainty):

| student | teacher | FixMatch | MoCo | BYOL |
| :-- | :-- | --: | --: | --: |
| default | default | 67.1 | 54.4 | 55.4 |
| BN | BN | 58.9 | 52.5 | 52.0 |
| BN | EMAN | 69.2 | 55.8 | 56.2 |
| BN | EMAN (m=0.9) | 69.0 | 51.2 | - |
| BN | EMAN (m=0.99999) | 54.6 | failed | - |
| BN | teacher PN (alpha=0.9) | 61.4 | 54.6 | 52.4 |
| BN | student PN (alpha=0.9) | 68.6 | 52.4 | failed |
| BN | teacher PN (alpha=0.999) | 60.9 | 55.5 | 54.8 |
| BN | student PN (alpha=0.999) | 69.2 | 55.7 | 56.2 |

Table `tab:norm`, same settings: GN/GN 63.3, 49.3, failed; IN/IN 61.3, 46.5, failed. Not on this project's task:
no benchmarks file.

## Ambiguities and reproduction notes
- Every number measures what training produces when the teacher normalizes a given way, because the teacher feeds
  the student's loss. None measures the readout error of fixed averaged weights. None compares the teacher's
  normalization with statistics recomputed for its weights.
- The teacher's window is short: $m$ = 0.999 per step is about 1,000 steps (standard reading of $1/(1-m)$; not stated
  in the text). I005's EMAs average over 1 and 5 epochs, about 9,766 and 48,828 steps at 10M rows in batches of
  1,024 (derived). Over a window that long the weights move further, and an average of past statistics drifts
  further from the statistics of the averaged weights (arxiv:2211.08403, Sec. Why does this phenomenon occur?).
  arxiv:2411.18704 used EMAN's statistics and saw its longest-window EMAs fail unless the statistics were recomputed
  (Sec. Batch Norm Statistics and EMA decay, Fig. `fig:ema_bn_vs_not`).
- "student PN" with $\alpha$ = 0.9 is the pairing of I005's old code (EMA weights, the live network's running
  statistics), but it sits inside the training loop. Its cost here (68.6 against 69.2 FixMatch; 52.4 against 55.8
  MoCo; BYOL failed) is not comparable with I005's readout error.

## Ideas to test
- **Candidate 2 for I005 (EMA of the BatchNorm buffers alongside the weights): not as the readout.** It costs nothing
  per readout. But the evidence for it covers about 1,000-step windows inside a training loop, and a direct
  comparison with recomputation (arxiv:2411.18704) shows it failing for long windows. Its assumption, that the
  weights change little within the window, fails for I005's 5-epoch EMA at weight decay 4e-2, where the logged
  error was largest.
- **Diagnostic, if the code is touched again.** Keep the buffer EMA alongside each weight EMA. At each readout, log
  its val AUC next to the re-estimated one. That measures candidate 2's error on this task at no training cost
  (one extra readout pass of the validation rows per EMA).

## Citation

```bibtex
@inproceedings{Cai2021ExponentialMA,
  title = {Exponential Moving Average Normalization for Self-supervised and Semi-supervised Learning},
  author = {Zhaowei Cai and Avinash Ravichandran and Subhransu Maji and Charless Fowlkes and Zhuowen Tu and Stefano Soatto},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages = {194--203},
  year = {2021},
  eprint = {2101.08482},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (step 2 of I005's study): Semantic Scholar returns an @Article with the venue in both journal and booktitle and the author "Zhuo-Wen Tu". Authors and title from the arXiv record; venue and pages 194-203 from the CVF open-access page of CVPR 2021 (openaccess.thecvf.com, Cai_Exponential_Moving_Average_Normalization_for_Self-Supervised_and_Semi-Supervised_Learning_CVPR_2021_paper).
