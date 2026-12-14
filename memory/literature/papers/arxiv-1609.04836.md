---
type: paper
id: arxiv:1609.04836
title: 'On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima'
authors: [Nitish Shirish Keskar, Dheevatsa Mudigere, Jorge Nocedal, Mikhail Smelyanskiy,
  Ping Tak Peter Tang]
year: 2016
venue: ICLR 2017
doi: null
url: https://arxiv.org/abs/1609.04836v2
code: null
datasets: [MNIST, TIMIT, CIFAR-10, CIFAR-100]
tags: [large-batch, sharp-minima, generalization-gap, adam]
relevance: low
status: read
ingested: '2026-12-14'
version: v2
categories: [cs.LG, math.OC]
source_sha256: f40397c9f2d9f277bafa7dfe952fe576bbb9041bb2ad8f73da6611c5bf3844a9
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): The stochastic gradient descent (SGD) method and its variants are algorithms of choice for many Deep Learning tasks. These methods operate in a small-batch regime wherein a fraction of the training data, say $32$-$512$ data points, is sampled to compute an approximation to the gradient. It has been observed in practice that when using a larger batch there is a degradation in the quality of the model, as measured by its ability to generalize. We investigate the cause for this generalization drop in the large-batch regime and present numerical evidence that supports the view that large-batch methods tend to converge to sharp minimizers of the training and testing functions - and as is well known, sharp minima lead to poorer generalization. In contrast, small-batch methods consistently converge to flat minimizers, and our experiments support a commonly held view that this is due to the inherent noise in the gradient estimation. We discuss several strategies to attempt to help large-batch methods eliminate this generalization gap.

Summary: with batches of 10% of the training set, Adam-trained networks reached training accuracy similar to batch 256
but lower test accuracy, which the authors attribute to sharp minimizers. The paper states that this gap is not
overfitting in the peak-then-decline sense, the shape I002 shows. Its large batches are about 1,000 times larger, as a
fraction of the data, than this project's batch 1024 on 10M rows, so it argues against batch size as I002's main cause.

## Claims
- **Main observation** (Sec. "Our Main Observation", framed box, l.146): "The lack of generalization ability is due to
  the fact that large-batch methods tend to converge to \textit{sharp minimizers} of the training function." *Shown*
  by sharpness measurements and parametric plots; the causal reading is the authors'.
- **Batch sizes compared** (Sec. "Numerical Experiments", l.200): "we used $10\%$ of the training data as batch size
  for the large-batch experiments and $256$ data points for small-batch experiments. We used the ADAM optimizer for
  both regimes." *Stated*.
- **Not overfitting** (same section, l.219): "We emphasize that the generalization gap is not due to
  \textit{over-fitting} or \textit{over-training} as commonly observed in statistics. This phenomenon manifest
  themselves in the form of a testing accuracy curve that, at a certain iterate peaks, and then decays due to the model
  learning idiosyncrasies of the training data. This is not what we observe in our experiments". *Shown* for F2 and
  C1 (Fig. `fig:not-overfitting`).
- **Augmentation closes the accuracy gap but not the sharpness** (Appendix "Data Augmentation", l.525): with
  reflections, rotations up to 10 degrees and translations, "while the LB method achieves accuracy comparable to the SB
  method (also with training data augmented), the sharpness of the minima still exists". *Shown* (Table
  `table:remedies-daug`).

## Methods and algorithms
Small-batch (256) against large-batch (10% of the data) Adam on six networks; sharpness measured as the largest loss
increase in a small box around the minimizer (Eq. `eqn:sharpness`), in the full space and in random 100-dimensional
subspaces; 1-D parametric interpolation between SB and LB solutions; remedies tried for LB: data augmentation,
conservative (proximal) training, adversarial (robust) training (Appendix "Attempts to Improve LB Methods").

## Mathematical formulations
Sharpness (Eq. `eqn:sharpness`): the maximum of f over a box of size epsilon (scaled by |x|+1) around the minimizer,
relative to f at the minimizer; epsilon = 1e-3 and 5e-4 in the tables.

## Architecture
F1: fully connected on MNIST; F2: fully connected on TIMIT; C1/C3: shallow convolutional (AlexNet-like) on
CIFAR-10/100; C2/C4: deep convolutional (VGG-like) on CIFAR-10/100 (Table `table:configs`, Appendix "Architecture of
Networks").

## Training protocol and hyperparameters
- Optimizer: Adam for both regimes; other optimizers for LB "led to similar results" (l.200). *Stated*.
- Batch: SB 256; LB 10% of the training set, i.e. 6,000 (MNIST) to 72,133 (TIMIT) rows (l.200 with Table
  `table:data`). *Stated* / *inferred* by arithmetic.
- Stopping: "trained, without any budget or limits, until the loss function ceased to improve" (l.201). *Stated*.
- Runs: "All experiments were conducted 5 times from different (uniformly distributed random) starting points"
  (l.200). *Stated*.
- Learning rate, regularization: *unknown* from the sections read.

## Published results
Not tabular, not HIGGS; nothing comparable with this project's metrics, nothing added to `benchmarks/`. Test accuracy,
SB against LB, mean +- std over 5 runs (Table `table:baseline`, l.204): F1 98.03 +- 0.07% vs 97.81 +- 0.07%; F2 64.02
+- 0.2% vs 59.45 +- 1.05%; C1 80.04 +- 0.12% vs 77.26 +- 0.42%; C2 89.24 +- 0.12% vs 87.26 +- 0.07%; C3 49.58 +- 0.39%
vs 46.45 +- 0.43%; C4 63.08 +- 0.5% vs 57.81 +- 0.17%. With augmentation (Table `table:remedies-daug`): C2 SB 89.82 +-
0.12% vs augmented LB 90.26 +- 1.15%; C4 63.05 +- 0.5% vs 65.88 +- 0.13%.

## Ambiguities and reproduction notes
1. The paper's "small batch" (256) is close to the project's "large" batch (1024), and its "large batch" is 10% of the
   data; at 10M rows, 10% would be 1,000,000 rows per step. Its results do not describe the batch-100 versus
   batch-1024 contrast between the DN and the modern MLP.
2. Later work disputes sharpness as the explanation (card arxiv:1811.03600, Sec. "Solution Quality", cites Dinh et al.
   on reparameterization); this card records the paper's own claims only.

## Ideas to test
- **I002: smaller batch is not a priority fix (2026-12-14).** I002 is the peak-then-decline curve the paper rules out
  for its own phenomenon (l.219), and the project's batch is 0.01% of the training rows, not 10% (l.200). Smaller
  batches cost wall-clock on the M5 (batch 100 is overhead-bound, lesson `batch-100-sgd-is-overhead-bound-on-apple-m5`),
  and card arxiv:1811.03600 found the batch effect to be about the step budget, while E009 showed more steps at batch
  1024 made the final model worse. Batch size returns only as part of an SGD arm (card arxiv:1705.08292) if the
  optimizer turns out to matter.
- **I003:** no bearing.

## Citation

```bibtex
@inproceedings{Keskar2016OnLT,
  title = {On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima},
  author = {Nitish Shirish Keskar and Dheevatsa Mudigere and Jorge Nocedal and Mikhail Smelyanskiy and Ping Tak Peter Tang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2017},
  eprint = {1609.04836},
  archivePrefix = {arXiv}
}
```
