---
type: paper
id: arxiv:2510.09768
title: Scaling Laws and Symmetry, Evidence from Neural Force Fields
authors: [Khang Ngo, Siamak Ravanbakhsh]
year: 2025
venue: International Conference on Learning Representations (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2510.09768v2
code: https://github.com/nnkhang19/scaling-laws-and-symmetry
datasets: [OpenMol neutral-molecule subset (34M training samples)]
tags: [equivariance, data-augmentation, test-time-augmentation, scaling-laws, symmetry-loss,
  multi-epoch, research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG, cs.AI, physics.comp-ph]
source_sha256: 3139a234eaf1d0b2079b452b1f78d330678d9760fae1b6dbb5fe891406a980f3
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): We present an empirical study in the geometric task of learning interatomic potentials, which shows equivariance matters even more at larger scales; we show a clear power-law scaling behaviour with respect to data, parameters and compute with ``architecture-dependent exponents''. In particular, we observe that equivariant architectures, which leverage task symmetry, scale better than non-equivariant models. Moreover, among equivariant architectures, higher-order representations translate to better scaling exponents. Our analysis also suggests that for compute-optimal training, the data and model sizes should scale in tandem regardless of the architecture. At a high level, these results suggest that, contrary to common belief, we should not leave it to the model to discover fundamental inductive biases such as symmetry, especially as we scale, because they change the inherent difficulty of the task and its scaling laws.

Molecular force fields (34M training molecules, one epoch): an unconstrained message-passing network against three
equivariant ones. The more symmetry is built in, the steeper the compute scaling; a symmetry loss (augmentation)
and test-time group averaging help the unconstrained model only by a constant, not in the exponent. Read with
arxiv:2410.23179, which finds a constant-factor advantage at equal exponents. For HIGGS it is the second
outside-physics data point on built-in symmetry against augmentation and test-time averaging (E017, E021, E033). Read
2026-12-19: Abstract, Key findings, Architectures, Symmetry loss, Dataset, Optimization, Hyper-parameter tuning, Effect
of symmetry loss, Effect of multi-epoch training, Conclusion, App. Test-time augmentation, App. Training instabilities
of vanilla transformers; Table `tab:consistency_law`.

## Claims
- **Exponents grow with built-in symmetry.** "Power-law exponents increase as the ``degree'' of equivariance grows,
  from non-equivariant (unconstrained) models to lower- to higher-order equivariant designs." (Key findings,
  l.625-649). *Shown* (Table `tab:consistency_law`).
- **A symmetry loss is not equivariance.** "Enforcing symmetry through loss does NOT seem to provide the same benefits
  as having an equivariant architecture." (Key findings); in detail, the sampled symmetry loss (M = 5 transformed
  copies, lambda = 1) raises the data exponent, lowers the parameter exponent and leaves the compute exponent
  unchanged while costing (M + 1) times the FLOPs (Sec. Effect of symmetry loss, l.995-1047). *Shown* on fitted
  exponents.
- **Test-time group averaging is a constant.** "group averaging yields only a minimal improvement in the performance
  of $\phi_\theta$ across all model sizes. Furthermore, this improvement saturates as the number of rotations, $M$,
  increases beyond a certain threshold" (App. Test-time augmentation, l.1423-1451). *Shown* (Fig.
  `fig:scaling_laws_test_time_augmentation`).
- **Multi-epoch training: augmentation restores the power law, equivariance pulls ahead.** On 1% of the data for 100
  epochs, without augmentation the power law "breaks down when the number of passes exceeds a certain threshold, as
  heavy data repetition induces overfitting"; with augmentation the same frontier returns; "the gap between data
  augmentation and equivariant networks continues to grow as compute increases through multi-epoch training" (Sec.
  Effect of multi-epoch training, l.1047-1058). *Shown*.
- **Vanilla transformers failed on this task.** "vanilla transformers fail to exhibit meaningful learning, as the
  learning curves saturate rapidly" (App. Training instabilities, l.1511-1525). *Shown*; that transformer also dropped
  the locality bias, so the failure is not attributable to the symmetry alone.

## Methods and algorithms
Four architectures (Sec. Architectures, l.684-695): unconstrained MPNN on relative position vectors; GemNet-OC
(invariant scalars, four-body); EGNN with several vector channels (Cartesian vectors, order 1); eSEN (higher-order
spherical tensors). Learning curves from schedule-free AdamW-style optimizers (Sec. Optimization) fitted to a
compute-frontier power law and a sum-power-law in N and D. Symmetry loss: Eq. `eq:symmetry_loss`, the task loss on M
Haar-sampled rotated copies. Test-time group averaging: the mean of the model over M sampled rotations.

## Mathematical formulations
- Symmetry loss (Eq. `eq:symmetry_loss`): $\mathcal{L}_{sym} = \frac1M \sum_i \mathcal{L}(\phi_\theta(\rho_{in}(g_i) x), \rho_{out}(g_i) y)$.
- Sum-power-law: $L(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ (Sec. Effect of symmetry loss).

## Architecture
Unconstrained MPNN ladder from depth 5, width 128 (222,404 parameters) upwards (Table `tab:scaling_ladder_mpnn`);
width scaled under muP with $\eta(w) = \eta^* w_{base}/w$, $\eta^* = 10^{-3}$ fixed at about 1M parameters (Sec.
Infinite-width scaling, l.726-728).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | OpenMol neutral subset, 34M training and 27K validation samples, about 9.2e8 atom tokens; one epoch in the main study (Sec. Dataset, l.713-715) | stated |
| optimizer | schedule-free AdamW-style (Sec. Optimization, l.715-717) | stated |
| tuning | 3 learning rates {1e-4, 5e-4, 1e-3} x 4 batch sizes {64-512} at about 1M parameters; "smaller batch sizes and larger learning rates resulted in lower validation losses" (Sec. Learning rates and batch sizes, l.720-722) | stated |
| width transfer | muP learning-rate rule above | stated |
| hardware | single A100 40 GB per model (l.726-728) | stated |
| seeds | not stated in the sections read; 95% intervals on fitted parameters (Table `tab:consistency_law`) | unknown |

## Published results
Compute-optimal frontier $L = F_c C^{-\gamma_c}$, compute in PFLOPs, 95% intervals (Table `tab:consistency_law`,
frontier fit): MPNN F 0.928 [0.925-0.930], gamma 0.142 [0.141-0.143]; MC-EGNN 0.775 [0.761-0.792], 0.173
[0.169-0.178]; GemNet-OC 0.488 [0.485-0.491], 0.255 [0.252-0.257]; eSEN 0.703 [0.696-0.712], 0.403 [0.401-0.406].
Energy and force regression losses: nothing comparable with this project's metrics; no benchmarks file.

## Ambiguities and reproduction notes
1. The unconstrained model is a message-passing network; the vanilla transformer failed outright, for reasons the
   paper does not separate (no locality, no symmetry). The comparison relevant to E034, a transformer with and
   without built-in symmetry, is not made here (arxiv:2410.23179 makes it).
2. The authors leave frame averaging and canonicalization out: "Our work completely ignores the family of
   architecture-agnostic equivariant models, such as frame averaging and canonicalization" (Conclusion,
   l.1058-1071). Which side of the gap they fall on is open.
3. The rotation group SO(3) acting on about 3n coordinates is much larger than HIGGS's azimuthal rotation and two
   reflections, and the targets are deterministic functions; the size of any effect does not transfer.

## Ideas to test
- **Built-in invariance over augmentation for the azimuthal rotation.** Consistent with E021 (symmetry copies gave
  the regularized MLP nothing) and E033 (test-time averaging gained +0.00094 val AUC for E028, a constant shift in
  this paper's terms): neither substitutes for an invariant model. The test on HIGGS is E034 with the azimuths taken
  relative to the lepton's (card arxiv:2410.23179, Ideas; FLAG: computes Delta phi). Expected gain unknown.

## Citation

```bibtex
@Article{Ngo2025ScalingLA,
 author = {Nhat Khang Ngo and Siamak Ravanbakhsh},
 booktitle = {International Conference on Learning Representations},
 journal = {ArXiv},
 title = {Scaling Laws and Symmetry, Evidence from Neural Force Fields},
 volume = {abs/2510.09768},
 year = {2025}
}
```
