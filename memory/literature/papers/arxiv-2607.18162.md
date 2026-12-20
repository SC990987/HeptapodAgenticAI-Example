---
type: paper
id: arxiv:2607.18162
title: 'The Calibration Channel Determines the Bayes-Error Proxy: An Exact Law for
  Temperature-Induced Distortion'
authors: [Shreyas Pradeepkumar Khandale]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2607.18162v1
code: null
datasets: [CIFAR-10, Fashion-MNIST, SVHN (eight binary tasks)]
tags: [bayes-error, calibration, temperature-scaling, ceiling]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG]
source_sha256: de63488bfa278a318f3f0ea071d234c02acd2f748351e6ab89d229b9985a7fa6
---

## TL;DR


> Abstract (verbatim): The soft-label Bayes-error estimator beta(z) = E[min(z, 1-z)] of Ishida et al. estimates the irreducible error of a binary task directly from probability-valued labels. Recent work by Ushio et al. showed that this estimator is fragile when the probabilities are not the true posterior: even perfectly calibrated soft labels can yield a substantially inaccurate estimate, and they propose isotonic calibration as a consistent remedy. We complement that line of work by characterizing exactly how the most widely used post-hoc calibration map -- temperature scaling -- distorts the proxy. We prove an exact, model-free identity reducing the temperature-scaled proxy to the classifier's margin distribution, from which we obtain (i) strict monotonicity in the temperature and (ii) a continuous bijection from the temperature axis onto the open interval (0, 1/2), so that a fixed classifier -- with fixed decisions and fixed 0-1 error -- can be made to report any proxy value whatsoever. Under a Gaussian model of the logits we further derive a two-parameter closed form for the entire proxy-versus-temperature curve. Across CIFAR-10, Fashion-MNIST, and SVHN (eight binary tasks), the proxy varies by 56x to 980x at constant test error, the closed form reproduces the empirical curve to within 0.018, and the calibration temperature that minimizes the expected calibration error does not coincide with any stable proxy value. Our results give a precise, predictive account of the distortion whose existence motivates calibration-based remedies, and they reinforce the practical recommendation that a proxy value is meaningful only together with the mechanism that produced its probabilities.

Summary: Proves that Ishida et al.'s soft-label Bayes-error proxy, fed with a classifier's temperature-scaled probabilities,
is a strictly increasing bijection of the temperature onto (0, 1/2): a fixed classifier with fixed error can report any
proxy value. Across eight binary image tasks the proxy varies 56x to 980x at constant test error. Plugging this
project's network probabilities into that proxy would measure the calibration channel, not HIGGS's Bayes error.

## Claims
- **Any value is reachable** (Abstract, l.59): "a \emph{fixed} classifier---with fixed decisions and fixed $0$--$1$
  error---can be made to report any proxy value whatsoever." *Shown* (Theorem `thm:bij`, Corollary `cor:bij`).
- **Empirical range** (Table `tab:main`, l.262-286): ratio of max to min proxy over $T \in [0.25, 5.0]$ from $56\times$
  (CIFAR-10 first5 vs. last5, test error 0.0339, $\beta(T)$ in $[0.003638, 0.2037]$) to $980\times$ (Fashion-MNIST
  garments vs. other, test error 0.0015, $\beta(T)$ in $[0.0001625, 0.1593]$). *Shown*.
- **Proxy can sit below the test error** (Sec. Experiments, l.260-262): "at small $T$ the proxy lies below the test
  error (the model appears better than Bayes-optimal), and at large $T$ it lies far above it." *Shown*.
- **Calibration does not fix it** (Abstract, l.64): "the calibration temperature that minimizes the expected
  calibration error does not coincide with any stable proxy value." *Shown*.
- **Recommendation** (Abstract, l.67): "a proxy value is meaningful only together with the mechanism that produced its
  probabilities." *Stated*.

## Methods and algorithms
Temperature sweep of a trained classifier's logits; exact identity reducing the proxy to the margin distribution
(Lemma `lem:fold`); Gaussian-logit closed form (Theorem `thm:closed`).

## Mathematical formulations
$\beta(T) = \mathbb{E}[\min(\sigma(\ell/T), 1-\sigma(\ell/T))]$, a function of the margin $|\ell(x)|$ (Sec. An exact
law for temperature-induced distortion).

## Architecture
ResNet-18 members (Setup, l.250); not relevant here.

## Training protocol and hyperparameters
Balanced binary tasks following Ishida et al.'s construction; five-member ResNet-18 deep ensemble on CIFAR-10,
temperature-scaled on a held-out split (Setup, l.250); $T \in [0.25, 5.0]$ (l.255). *Stated*.

## Published results
Table `tab:main` as above. No tabular or HIGGS data.

## Ambiguities and reproduction notes
1. 2026 preprint, v1 only; not peer reviewed at ingestion.
2. It cites a remedy by Ushio et al. (isotonic calibration) that is not carded here.

## Ideas to test
- **None.** It rules out reading a ceiling off this project's predicted probabilities.

## Citation

```bibtex
@article{Khandale2026The,
  title = {The Calibration Channel Determines the Bayes-Error Proxy: An Exact Law for Temperature-Induced Distortion},
  author = {Shreyas Pradeepkumar Khandale},
  year = {2026},
  eprint = {2607.18162},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
