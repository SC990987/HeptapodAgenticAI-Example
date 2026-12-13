---
type: paper
id: arxiv:1810.04066
title: Deep learning with differential Gaussian process flows
authors: [Pashupati Hegde, Markus Heinonen, Harri Lähdesmäki, Samuel Kaski]
year: 2018
venue: null
doi: null
url: https://arxiv.org/abs/1810.04066v2
code: null
datasets: [HIGGS (UCI), SUSY (UCI)]
tags: [gaussian-process, higgs, full-data-auc]
relevance: low
status: read
ingested: '2026-12-13'
version: v2
categories: [cs.LG, stat.ML]
source_sha256: a44e270ff2d5615edaafb77e6d3aa7f3114a7fe2f71e45173d8569179bc7a490
---

## TL;DR

> Abstract (verbatim): We propose a novel deep learning paradigm of differential flows that learn a stochastic differential equation transformations of inputs prior to a standard classification or regression function. The key property of differential Gaussian processes is the warping of inputs through infinitely deep, but infinitesimal, differential fields, that generalise discrete layers into a dynamical system. We demonstrate state-of-the-art results that exceed the performance of deep Gaussian processes and neural networks

Summary: a Gaussian-process classifier/regressor whose inputs are first warped by a stochastic differential
equation whose drift and diffusion come from a sparse GP vector field ("differential GP"). It is evaluated on
UCI regression sets and on full UCI HIGGS and SUSY with AUC. On HIGGS its best AUC is 0.846 (appendix table),
well below the 0.885 deep network of Baldi et al. that the same table copies in; the main text swaps the HIGGS and
SUSY labels (see Ambiguities). Relevance here: one more full-HIGGS AUC data point for kernel/GP methods, not a
candidate technique.

## Claims

- **HIGGS/SUSY result as stated in the main text** (Sec. "UCI classification benchmarks", source l.437):
  "On the HIGGS dataset, the proposed DiffGP model shows state-of-the-art (0.878) results, equal or even better
  than the earlier reported results using DGPs (0.877) and DNNs (0.876). On the SUSY dataset, we reach the
  performance of 4-hidden layer DGP (0.841) with non-temporal DiffGP (0.842)." and "The temporal DiffGP model gives
  an AUC of 0.878 on HIGGS and 0.846 on SUSY datasets matching the best reported results of DGP". These dataset
  labels contradict the paper's own appendix table, where 0.876/0.877/0.878 are in the SUSY column and
  0.841/0.842/0.846 in the HIGGS column (Ambiguity 1). Shown in the table, read correctly: DiffGP does not beat the
  DNN on HIGGS.
- **Baselines are copied, not rerun** (l.437): "compare the results with the previously reported results using DGP
  \citep{salimbeni2017} and DNN \citep{baldi2014searching}". The DNN entry (HIGGS 0.885) is the Baldi et al. value,
  obtained on Baldi's fixed split, not on this paper's random 90/10 split.
- **Abstract claim** (verbatim, abstract): "We demonstrate state-of-the-art results that exceed the performance of
  deep Gaussian processes and neural networks." For HIGGS this is not supported by the appendix table (0.846 vs DNN
  0.885).

## Methods and algorithms

- Inputs x are transported by an SDE dx_t = mu(x_t) dt + sqrt(Sigma(x_t)) dW_t for flow time T (Euler-Maruyama),
  where mu and Sigma are the posterior mean and covariance of a sparse vector-valued GP conditioned on M inducing
  vectors (Sec. "Deep differential Gaussian process", l.255-280). A GP predictor g(x_T) then classifies or regresses.
  T = 0 reduces to a standard GP (l.256).
- Stochastic variational inference: all inducing vectors/locations, kernel lengthscales and signal variances of the
  flow and the predictor are optimized jointly against an ELBO (eq. elbo3, l.369; l.415).
- Temporal extension: the vector field also depends on time, with spatial and temporal inducing points (Sec.
  "Spatio-temporal fields", l.286-305); used on HIGGS/SUSY with 100 spatial and 3 temporal inducing vectors (l.437).

## Mathematical formulations

- SDE flow (eq. sdeflow, l.261): d x_t = mu(x_t) dt + sqrt(Sigma(x_t)) dW_t, with
  mu(x) = K_{xZ} K_{ZZ}^{-1} vec(U_f) and Sigma(x) = K_{xx} - K_{xZ} K_{ZZ}^{-1} K_{Zx} (l.264-267).
- Predictor (eq. diffgp, l.253): g(x_T) ~ GP(0, K(x_T, x'_T)).

## Architecture

Not a neural network. Sparse GP vector field (M = 100 inducing points for the classification runs, table l.894-905)
feeding a sparse GP classifier; RBF kernel with ARD is stated for the regression runs (l.430) and not restated for
classification.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Data | HIGGS, N = 11,000,000, D = 28 (all 28 features inferred from D = 28) | stated (table, l.884-886) |
| Split | "random 90% / 10% training and test splits" | stated (table caption, l.908) |
| Validation set / model selection | none described | unknown |
| Number of repeats on HIGGS | not stated; regression runs are "repeated 20 times" (l.430) | unknown for HIGGS |
| Uncertainty on HIGGS AUC | none reported | stated (table has no spread) |
| Inducing points | M = 100 (non-temporal); M_s = 100 spatial + M_t = 3 temporal (temporal model) | stated (table l.894-905; l.437) |
| Flow time | t = 1, 3, 5 | stated (table) |
| Kernel | RBF with ARD (stated for regression, l.430) | inferred for classification |
| Optimizer, batch size, iterations, learning rate | not given in the text read | unknown |
| Software | TensorFlow autodiff for SDE gradients (l.415) | stated |

## Published results

Appendix B table "Test AUC values for large-scale classification datasets. Uses random 90% / 10% training and test
splits." (source l.876-908), HIGGS column (SUSY in parentheses):

| Model | HIGGS AUC | (SUSY AUC) |
|---|---|---|
| DNN (copied from Baldi et al.) | 0.885 | (0.876) |
| Sparse GP M=100 | 0.785 | (0.875) |
| Sparse GP M=500 | 0.794 | (0.876) |
| Deep GP M=100, L=2 / 3 / 4 / 5 | 0.830 / 0.837 / 0.841 / 0.846 | (0.877 each) |
| DiffGP M=100, t=1 / 3 / 5 | 0.840 / 0.841 / 0.842 | (0.878 each) |
| DiffGP temporal, M_s=100, M_t=3, t=5 | 0.846 | (0.878) |

Single values, no spread, number of runs not stated. Not comparable with 0.893: random 90/10 split rather than the
paper's fixed rows, unknown repeats, and no validation-based selection described. No benchmarks file was written
(different protocol from `benchmarks/higgs_baldi2014.yaml`).

## Ambiguities and reproduction notes

1. **HIGGS and SUSY labels are swapped in the main text** (l.437 vs table l.876-908). Resolved in favour of the
   table: its column headers carry the dataset sizes (HIGGS N = 11,000,000, D = 28; SUSY 5,500,000, D = 18), and its
   DNN row matches Baldi et al.'s published values for the deep network on the complete feature sets, HIGGS 0.885
   (card `arxiv:1402.4735`, Table 1) and SUSY 0.876 (Baldi et al. source `literature_src/1402.4735v2`, SUSY table,
   l.492). So on HIGGS the best DiffGP is 0.846, not 0.878.
2. The DNN and DGP rows are "previously reported results" (l.437), so the table mixes protocols: only the DiffGP
   (and possibly sparse GP) rows come from this paper's random 90/10 splits. The DGP numbers come from Salimbeni &
   Deisenroth 2017, which has no card here; nothing about its protocol is stated in this card.
3. The abstract's "exceed the performance of ... neural networks" holds for SUSY in the table (0.878 vs 0.876) but
   not for HIGGS.

## Ideas to test

None for this project: GP/kernel models reach at most 0.846 on full HIGGS here, far below the project's reproduced deep network
(five-seed test AUC 0.8836 +- 0.0019 on the paper's test rows, experiment record E003, results table). Useful only as a reference point that inducing-point GPs, even deep or with SDE
warping, do not approach deep networks on this dataset.

## Citation

```bibtex
@article{Hegde2018Deep,
  title = {Deep learning with differential Gaussian process flows},
  author = {Pashupati Hegde and Markus Heinonen and Harri Lähdesmäki and Samuel Kaski},
  year = {2018},
  eprint = {1810.04066},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
