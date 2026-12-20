---
type: paper
id: arxiv:1805.04770
title: Born Again Neural Networks
authors: [Tommaso Furlanello, Zachary C. Lipton, Michael Tschannen, Laurent Itti,
  Anima Anandkumar]
year: 2018
venue: ICML 2018
doi: null
url: https://arxiv.org/abs/1805.04770v2
code: null
datasets: [CIFAR-10, CIFAR-100, Penn Tree Bank]
tags: [self-distillation, born-again, distillation, ensemble, research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [stat.ML, cs.AI, cs.LG]
source_sha256: c484885e138d72e5c253fa9e68acafd92857c5fdc016f7128454953c4a65fce6
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Knowledge Distillation (KD) consists of transferring âknowledgeâ from one machine learning model (the teacher) to another (the student). Commonly, the teacher is a high-capacity model with formidable performance, while the student is more compact. By transferring knowledge, one hopes to benefit from the studentâs compactness, without sacrificing too much performance. We study KD from a new perspective: rather than compressing models, we train students parameterized identically to their teachers. Surprisingly, these Born-Again Networks (BANs), outperform their teachers significantly, both on computer vision and language modeling tasks. Our experiments with BANs based on DenseNets demonstrate state-of-the-art performance on the CIFAR-10 (3.5%) and CIFAR-100 (15.5%) datasets, by validation error. Additional experiments explore two distillation objectives: (i) Confidence-Weighted by Teacher Max (CWTM) and (ii) Dark Knowledge with Permuted Predictions (DKPP). Both methods elucidate the essential components of KD, demonstrating the effect of the teacher outputs on both predicted and non-predicted classes.

Born-again networks: retrain a network of the same architecture on its trained teacher's output distribution (cross
entropy to the teacher's softmax), with the teacher's schedule. On CIFAR-100 every DenseNet student beat its identical
teacher (16.00-16.95% against 16.87-18.25% test error), three of four Wide-ResNet students did, later generations
gained less, and averaging the generations (BAN ensembles) gained more. For HIGGS: the self-distillation candidate for
E034's transformer, a teacher from q018 and one more transformer run; the evidence is multi-class image data, where
the soft targets carry 100 class probabilities, against one probability per event here. Read 2026-12-19: Abstract,
Secs. Born-again networks, Sequence of teaching selves, Experiments (baselines, BAN-DenseNet and ResNet), Results on
CIFAR-100 (BAN, sequence, ensembles, non-argmax logits), Discussion; Tables `cifar100`, `cifar100res`.

## Claims
- **Students parameterized like their teachers beat them.** "we train students parameterized identically to their
  teachers. Surprisingly, these \emph{Born-Again Networks} (BANs), outperform their teachers significantly, both on
  computer vision and language modeling tasks" (Abstract). *Shown* (Tables `cifar100`, `cifar100res`); single runs per
  entry (no spread reported) and "significantly" is not backed by a test in the sections read.
- **CIFAR-100, DenseNets.** Teacher against BAN test error: DenseNet-112-33 18.25 to 16.95; 90-60 17.69 to 16.69;
  80-80 17.16 to 16.36; 80-120 16.87 to 16.00 (Table `cifar100`). Teacher-only targets beat labels plus teacher (BAN+L
  17.68, 16.93, 16.5, 16.41): "The improvement of fully removing the label supervision is systematic across modality"
  (Sec. CIFAR-100, l.817-859). *Shown*.
- **Wide-ResNets.** "all but one Wide-ResNnet student improve over their identical teacher": 30.05 to 29.43, 25.32 to
  24.38, 20.88 to 20.93, 19.08 to 18.25 (Table `cifar100res`). *Shown*.
- **Generations saturate; their ensembles gain.** "Training BANs for multiple generations leads to inconsistent but
  positive improvements, that saturate after a few generations" (Sec. Sequence of teaching selves, l.859-870); BAN-1
  to BAN-3 and ensembles of 2 and 3 generations, e.g. DenseNet-80-80 16.26 / 16.30 / 15.5, Ens*2 15.46, Ens*3 15.14
  (Table `cifar100`). *Shown*.
- **Not only the non-argmax classes matter.** Confidence weighting by the teacher's maximum (CWTM) "still brings
  improvements for three models out of four, suggesting that the information contained in pre-trained models can be
  used to rebalance the training set, by giving less weight to training samples for which the teacher's output
  distribution is not concentrated on the max" (Sec. Effect of non-argmax logits, l.874-884). *Shown*; the mechanism is
  the authors' suggestion.

## Methods and algorithms
BAN: train the teacher by ERM, then a student of the same architecture by cross entropy to the teacher's output
distribution (or to labels plus teacher, BAN+L), "using the same training schedule originally used to train the
teacher networks" (Sec. BAN-DenseNet and ResNet, l.746-755). Sequences: generation k learns from generation k-1;
BAN ensembles average the generations' predictions (Sec. Sequence of teaching selves, l.582-600). Variants that tied
students to teachers (shared layers, activation losses) "systematically perform slightly worse than the simple KD via
cross entropy" (l.746-755).

## Mathematical formulations
- BAN loss: $\mathcal{L}(f(x, \arg\min_{\theta_1}\mathcal{L}(y, f(x,\theta_1))), f(x,\theta_2))$ (Sec. Born-again
  networks).
- BAN ensemble: $\hat f^k(x) = \sum_{i=1}^k f(x,\theta_i)/k$.

## Architecture
DenseNet-BC (112-33, 90-60, 80-80, 80-120), Wide-ResNet-28-(1, 2, 5, 10); LSTM language models on Penn Tree Bank (not
read).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | CIFAR-10 and CIFAR-100 (standard splits), Penn Tree Bank | stated |
| students | same schedule as the teacher, after the teacher's convergence (Sec. BAN-DenseNet and ResNet) | stated |
| Wide-ResNet recipe | following Zagoruyko and Komodakis (Sec. Baselines) | stated by reference |
| optimizer, lr, epochs | not given in the sections read | unknown |
| seeds | BAN and BAN-1 differ in seed (caption of Table `cifar100`); one run per entry | inferred from the tables, which give no spread |
| selection | the Abstract reports "validation error", the tables "test error" | ambiguous (see below) |

## Published results
CIFAR-100 test error (Table `cifar100`): see Claims; best single model BAN-3-DenseNet-80-80 15.5; best ensemble
BAN-3-DenseNet-BC-80-120 Ens*3 14.9 (Sec. BAN-Ensemble). Wide-ResNet (Table `cifar100res`): see Claims. Not this
project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. The Abstract states results "by validation error" while the tables say "Test error"; CIFAR has no separate
   validation split in the standard protocol, so model selection on the test split cannot be excluded from the
   sections read.
2. Single runs without spread: differences of 0.1-0.3 points (e.g. Wide-ResNet-28-5, 20.88 against 20.93) are within
   typical seed noise for CIFAR, which the paper does not report.
3. Multi-class targets (100 probabilities) carry more information than a binary probability; the CWTM result (a
   per-example weight from the teacher's confidence also helped) is the part closest to a binary task.

## Ideas to test
- **Born-again E034 (self-distillation).** Teacher: one q018 seed of the chosen variant at its kept EMA, its training
  probabilities cached once (one forward pass over 10M rows; our estimate about a minute on the GPU from E034's 166 s per training epoch);
  student: E034's recipe at a different seed, BCE against the teacher's probability (`higgs.distill` with one teacher).
  Control: the q018 seeds. Expected: unknown; a reasonable ceiling is the two-seed transformer ensemble's gain over one
  seed (the 2e-3 and 4e-3 checks together read +0.00142 over the better, exploratory, E034 Analysis item 6), on the reading
  (ours, not the paper's) that a born-again student at best approximates that ensemble.
  Cost: one E034 seed per student (about 1.85 h at 40 epochs).

## Citation

```bibtex
@Article{Furlanello2018BornAN,
 author = {T. Furlanello and Zachary Chase Lipton and Michael Tschannen and L. Itti and Anima Anandkumar},
 booktitle = {International Conference on Machine Learning},
 pages = {1602-1611},
 title = {Born Again Neural Networks},
 year = {2018}
}
```
