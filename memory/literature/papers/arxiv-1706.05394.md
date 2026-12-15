---
type: paper
id: arxiv:1706.05394
title: A Closer Look at Memorization in Deep Networks
authors: [Devansh Arpit, Stanisław Jastrzębski, Nicolas Ballas, David Krueger, Emmanuel
    Bengio, Maxinder S. Kanwal, Tegan Maharaj, Asja Fischer, Aaron Courville, Yoshua
    Bengio, Simon Lacoste-Julien]
year: 2017
venue: ICML 2017
doi: null
url: https://arxiv.org/abs/1706.05394v2
code: null
datasets: [MNIST, CIFAR-10]
tags: [memorization, noisy-labels, dropout, regularization]
relevance: medium
status: read
ingested: '2026-12-14'
version: v2
categories: [stat.ML, cs.LG]
source_sha256: b8c7e0bd340cd81662cafe0209d0e2627c6216bec680c1d632e107d22cbfde83
---

## TL;DR

> Abstract (verbatim): We examine the role of memorization in deep learning, drawing connections to capacity, generalization, and adversarial robustness. While deep networks are capable of memorizing noise data, our results suggest that they tend to prioritize learning simple patterns first. In our experiments, we expose qualitative differences in gradient-based optimization of deep neural networks (DNNs) on noise vs. real data. We also demonstrate that for appropriately tuned explicit regularization (e.g., dropout) we can degrade DNN training performance on noise datasets without compromising generalization on real data. Our analysis suggests that the notions of effective capacity which are dataset independent are unlikely to explain the generalization performance of deep networks when trained with gradient based methods because training data itself plays an important role in determining the degree of memorization.

Summary: networks trained with SGD fit the regular part of real data first and memorize noise (random labels or
random inputs) later; explicit regularizers can slow the memorization of noise while leaving learning on real data
intact, and among those tested dropout did so best. For I002 it supplies the mechanism (fit the signal, then the
noise) and the evidence that dropout targets memorization more selectively than weight decay or input noise. Image
data (MNIST, CIFAR-10) with synthetic noise; results in figures only.

## Claims
- **Patterns first** (Abstract, l.145): "While deep networks are capable of memorizing noise data, our results suggest
  that they tend to prioritize learning simple patterns first." *Shown* (critical-sample and loss-sensitivity
  analyses, Secs. "DNNs Learn Patterns First" and "Loss-Sensitivity in Real vs. Random Data").
- **Regularizers slow memorization selectively** (Sec. "Effect of Regularization on Learning", l.566): "Our findings
  extend their claim and indicate that explicit regularizations can substantially limit the speed of memorization of
  noise data without significantly impacting learning on real data." *Shown* (Figs. `fig:reg_pattern`,
  `fig:randY_capping`).
- **Dropout is the most effective of those tested** (same section, l.575-576): "Our results show that different
  regularizers target memorization behavior to different extent -- dropout being the most effective. We find that
  dropout, especially coupled with adversarial training, is best at hindering memorization without reducing the
  model's ability to learn." *Shown*, against input dropout, input and hidden Gaussian noise and weight decay
  (range 0-1, l.569).
- **Noise needs more capacity** (Sec. "Effects of capacity and dataset size on validation performances", l.342): "On
  MNIST, we found that the optimal validation performance requires a higher capacity model in the presence of noise
  examples". *Shown* for noisy inputs on MNIST and CIFAR-10; no capacity effect for random labels on CIFAR-10 (same
  section).

## Methods and algorithms
Train on real data, on data with random labels (randY) or random inputs (randX), or mixtures; compare training curves,
per-example loss sensitivity and critical samples; then sweep regularizers and plot the final training accuracy on
randY against the best validation accuracy on real CIFAR-10 (Sec. "Effect of Regularization on Learning").

## Mathematical formulations
Critical sample ratio (Sec. "Critical Sample Ratio (CSR)"): the fraction of data points with an adversarial example
inside a small box; not needed for I002.

## Architecture
2-layer ReLU MLPs with 4096 units on MNIST; a small AlexNet-style CNN with batch normalization on CIFAR-10 (Sec.
"Experiment Details", l.225-240).

## Training protocol and hyperparameters
- MLPs: "trained for $1000$ epochs with SGD and learning rate $0.01$" (l.229). *Stated*.
- CNNs: SGD with momentum 0.9, lr 0.01 halved every 15 epochs (Sec. "Experiment Details"). *Stated*.
- Regularizer ranges (l.569): dropout 0-0.9, input dropout 0-0.9, input Gaussian noise std 0-5, hidden Gaussian
  noise 0-0.3, weight decay 0-1, dropout with adversarial training. *Stated*.
- Batch size, number of seeds: *unknown* from the sections read.

## Published results
Figures only (Figs. `fig:reg_pattern`, `fig:randY_capping`, `fig:val_acc__vs__capacity`); no numbers in the text for
the regularizer comparison. Not tabular, not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. "Noise" here is random labels or random inputs on clean image tasks, where a correct label exists for every image.
   In HIGGS the labels are the true generator classes and the "noise" is the overlap of the two classes (no published
   test AUC above 0.893): what a network memorizes is the outcome of a coin flip given x, not a corrupted label. The
   pattern-then-noise order is plausible there too (I002: val AUC peaks at epochs 11-29 while training AUC keeps
   rising), but this paper does not test that kind of noise.
2. The regularizer ranking is read from a figure and depends on the swept ranges; weight decay is the coupled L2 of
   SGD with momentum, not AdamW's decoupled form.

## Ideas to test
- **I002: dropout in the hidden layers (2026-12-14).** Of the regularizers this paper compared, dropout hindered
  memorization of noise most without slowing learning on real data (l.575-576). For the 5x512 lr-4e-3 recipe:
  `model.dropout` 0.1 and 0.2 (the agenda's range), config only, about the same 0.3 h per 40-epoch seed (dropout masks
  add little to a compute-bound step). Expected: a smaller fixed-weight gap and a smaller late decline; the size is
  uncertain because the evidence elsewhere is mixed: dropout alone lowered balanced accuracy on a 98K-row Higgs
  subset (66.87 against 67.75, card arxiv:2106.11189), did not help the 40M-row Higgs tau-tau DN, which was not
  overfitting (card arxiv:1410.3469), and did not stop multi-epoch overfitting in 10M-row CTR data (card
  arxiv:2209.06053), where the mechanism differs. Pair it with the decay arm rather than replace it.
- **I003:** dropout does not prevent dead layers; no direct bearing.
- **Our results (I002 screen, 2026-12-14):** dropout 0.1 and 0.2 under AdamW at lr 4e-3 collapsed the unnormalized
  5x512 to a constant output in all 6 runs (E015, E016; I003), so its effect on memorization was not measured.

## Citation

```bibtex
@inproceedings{Arpit2017A,
  title = {A Closer Look at Memorization in Deep Networks},
  author = {Devansh Arpit and Stanisław Jastrzębski and Nicolas Ballas and David Krueger and Emmanuel Bengio and Maxinder S. Kanwal and Tegan Maharaj and Asja Fischer and Aaron Courville and Yoshua Bengio and Simon Lacoste-Julien},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {70},
  year = {2017},
  eprint = {1706.05394},
  archivePrefix = {arXiv},
  primaryClass = {stat.ML}
}
```
