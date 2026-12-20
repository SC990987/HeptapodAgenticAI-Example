---
type: paper
id: arxiv:2202.00395
title: Is the Performance of My Deep Network Too Good to Be True? A Direct Approach
  to Estimating the Bayes Error in Binary Classification
authors: [Takashi Ishida, Ikko Yamane, Nontawat Charoenphakdee, Gang Niu, Masashi
    Sugiyama]
year: 2023
venue: ICLR 2023
doi: null
url: https://arxiv.org/abs/2202.00395v2
code: null
datasets: [CIFAR-10H, Fashion-MNIST-H, ICLR OpenReview papers 2017-2023]
tags: [bayes-error, soft-labels, ceiling]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: 78d0410dcb3922c58c1d3e29a9c02ae86db94d9ee4bdc3b8196aaa6bff705de0
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): There is a fundamental limitation in the prediction performance that a machine learning model can achieve due to the inevitable uncertainty of the prediction target. In classification problems, this can be characterized by the Bayes error, which is the best achievable error with any classifier. The Bayes error can be used as a criterion to evaluate classifiers with state-of-the-art performance and can be used to detect test set overfitting. We propose a simple and direct Bayes error estimator, where we just take the mean of the labels that show \emph{uncertainty} of the class assignments. Our flexible approach enables us to perform Bayes error estimation even for weakly supervised data. In contrast to others, our method is model-free and even instance-free. Moreover, it has no hyperparameters and gives a more accurate estimate of the Bayes error than several baselines empirically. Experiments using our method suggest that recently proposed deep networks such as the Vision Transformer may have reached, or is about to reach, the Bayes error for benchmark datasets. Finally, we discuss how we can study the inherent difficulty of the acceptance/rejection decision for scientific articles, by estimating the Bayes error of the ICLR papers from 2017 to 2023.

Summary: A model-free Bayes-error estimator: the mean of min(c, 1-c) over soft labels c = p(y=+1|x). Noisy soft labels
bias it unless sign labels sign[p(y=+1|x)-0.5] are available; hard labels count as noisy soft labels. For HIGGS
(one hard label per event, no soft labels, no simulator, no Bayes sign) the estimator has nothing to work with.

## Claims
- **Estimator** (Sec. Estimation with ordinary data, Eq. `eq:empBER_softlabels`, l.1123): $\hat\beta = \frac1n\sum_i
  \min\{c_i, 1-c_i\}$, with $c_i = p(y=+1\mid x_i)$; unbiased (Proposition `thm:hatbeta_unbiasedness`). *Shown*.
- **Noisy soft labels need sign labels** (l.1171): "This issue can be fixed if we have an additional binary signal that
  shows if the instance is likely to be more positive or negative. Formally, if we have access to sign labels, i.e.,
  $s_i = \sign \left[p(y=+1|\bmx_i) - 0.5\right]$". Estimator Eq. `eq:empBER_modified` (l.1175). *Shown*.
- **Hard labels** (l.1212): "Surprisingly, we can regard the usual hard labels as a special case of noisy soft labels."
  *Shown*.
- **Without sign labels** (l.1200): "If in practice we do not have access to sign labels, we cannot use the unbiased
  estimator $\hat{\beta}_{\mathrm{Noise}}$ and we have no choice but to use the biased estimator $\tilde{\beta}$."
  *Stated*.
- **SOTA near Bayes error on image benchmarks** (Abstract, l.1015): "recently proposed deep networks such as the Vision
  Transformer may have reached, or is about to reach, the Bayes error for benchmark datasets." *Shown* with multi-
  annotator soft labels (CIFAR-10H).

## Methods and algorithms
Soft-label, uncertainty-label, noisy-soft-label (with sign labels) and positive-confidence estimators (Secs. Estimation
with ordinary data; Estimation with positive-confidence data). Multiple annotators per instance supply noisy soft
labels (l.1205-1207).

## Mathematical formulations
$\beta = \mathbb{E}_x[\min\{p(y=+1\mid x), p(y=-1\mid x)\}]$ (Eq. `eq:BER_softlabels`, l.1117).
$\hat\beta_{Noise} = \frac1n(\sum_{s_i=+1}(1-u_i) + \sum_{s_i=-1}u_i)$ (Eq. `eq:empBER_modified`), deviation bound
$\sqrt{\log(2/\delta)/(2n)}$ (Proposition `thm:checkbeta_consistency`).

## Architecture
Not applicable.

## Training protocol and hyperparameters
Not applicable (estimator); experiments not read in detail.

## Published results
Not copied; no tabular or HIGGS data.

## Ambiguities and reproduction notes
1. For HIGGS (inferred from Eq. `eq:empBER_modified`): with one hard label per row, $\tilde\beta$ is identically 0; with
   a model's decisions in place of the Bayes sign labels, $\hat\beta_{Noise}$ becomes that model's error rate, an upper
   bound on the Bayes error rather than an estimate of it.
2. Using a network's predicted probabilities as soft labels is circular and depends on its calibration temperature
   (card `arxiv:2607.18162`, Table `tab:main`).

## Ideas to test
- **None for HIGGS.** The estimator needs soft labels or many labels per event, which this dataset lacks.

## Citation

```bibtex
@InProceedings{Ishida2022IsTP,
 author = {Takashi Ishida and Ikko Yamane and Nontawat Charoenphakdee and Gang Niu and Masashi Sugiyama},
 booktitle = {International Conference on Learning Representations},
 title = {Is the Performance of My Deep Network Too Good to Be True? A Direct Approach to Estimating the Bayes Error in Binary Classification},
 year = {2023}
}
```

Card year set from 2022 (arXiv) to 2023 on 2026-12-20 to match the venue (ICLR 2023) and the BibTeX entry; the key keeps the
year labmind assigned.
