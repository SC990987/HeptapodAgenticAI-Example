---
type: paper
id: arxiv:2410.23179
title: Does equivariance matter at scale?
authors: [Johann Brehmer, Sönke Behrends, Pim de Haan, Taco Cohen]
year: 2024
venue: Transactions on Machine Learning Research (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2410.23179v2
code: null
datasets: [rigid-body interactions (Kubric MOVi-B recreation, 4e5 trajectories)]
tags: [equivariance, data-augmentation, scaling-laws, transformer, symmetry, research-2026-12-19]
relevance: high
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG]
source_sha256: b0a50442310d67d124a19dd0e45d2c0c3acc67baa591ea4cd34b53771a0f8091
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Given large datasets and sufficient compute, is it beneficial to design neural architectures for the structure and symmetries of each problem? Or is it more efficient to learn them from data? We study empirically how equivariant and non-equivariant networks scale with compute and training samples. Focusing on a benchmark problem of rigid-body interactions and on general-purpose transformer architectures, we perform a series of experiments, varying the model size, training steps, and dataset size. We find evidence for three conclusions. First, equivariance improves data efficiency, but training non-equivariant models with data augmentation can close this gap given sufficient epochs. Second, scaling with compute follows a power law, with equivariant models outperforming non-equivariant ones at each tested compute budget. Finally, the optimal allocation of a compute budget onto model size and training duration differs between equivariant and non-equivariant models.

A pre-LN transformer and an E(3)-equivariant transformer (GATr), plus the transformer with symmetry augmentation, are
compared on a physics-simulation regression task over three orders of magnitude of training compute and five orders of
magnitude of unique training data. Augmentation closes the data-efficiency gap only after many epochs; at equal
compute the equivariant model is ahead at every budget, even with unlimited data. For HIGGS: the strongest
outside-physics evidence on built-in symmetry against augmentation, the question E017/E021 (augmentation, MLP) left
open for the transformer. Read 2026-12-19 (outside-physics research for E034): Abstract, Secs. Dataset, Baseline and
Equivariant architecture, Optimization, Experiments, Scaling-law ansatz and fit, Scaling with compute, Optimal
allocation, Scaling with data, Discussion 1-3, Limitations; Table `tbl:confidence_intervals`.

## Claims
- **Augmentation closes the data-efficiency gap only with many epochs.** "we find a non-equivariant model trained with
  data augmentation performs just as well as the equivariant architecture, at least when the number of epochs (\ie
  repeated uses of the same training sample) is sufficiently large" (Discussion 1, l.692-700). And: "data augmentation
  does not make a difference when training for a single epoch on a large dataset [...] when training for thousands of
  epochs on a small dataset, data augmentation makes a baseline transformer as data-efficient as an equivariant model"
  (Sec. Scaling with data, l.670-686). *Shown* (Fig. `fig:data_scaling`), one task; the number of runs per point is not stated.
- **Equivariance wins at every compute budget, even with unlimited data.** "for any fixed compute budget, even in the
  infinite-data limit, it clearly outperforms the baseline method [...] this benefit is approximately constant over
  the range of compute budgets we study" (Discussion 2, l.700-713); "the equivariant model achieves a loss that is
  lower by approximately a factor of 2" (Sec. Scaling with compute, l.629-648). *Shown* in nominal FLOPs; the authors
  add: "In practice, non-equivariant architectures may be easier to optimize for high FLOP throughput, in which case it
  remains to be seen which architecture is more efficient" (l.700-713).
- **Different size/length trade-offs.** "For small compute budget, a compute-optimal equivariant transformer is
  significantly smaller than a compute-optimal baseline transformer. This gap becomes smaller for larger compute
  budgets." (Discussion 3, l.713-725). *Shown* by the fitted allocation exponents (Table `tbl:confidence_intervals`).
- **No data-scaling law fits.** "For the scaling with the size of the training dataset, we do not find a scaling law
  that convincingly describes our experiments" (Sec. Scaling-law ansatz, l.500-520). *Stated*.

## Methods and algorithms
Two experiment series (Sec. Experiments, l.426-439): (1) compute scaling in the practically infinite-data setting,
budgets 1e16 to 1e19 nominal FLOPs, several (model size, training length) splits per budget, both architectures; (2)
data scaling at 1e18 FLOPs with each architecture's compute-optimal size and length, unique data from 2e6 to 2e11
tokens ("The lower end of this scan corresponds to training for $6 \cdot 10^5$ epochs"), three models per point:
baseline, equivariant, baseline with augmentation ("symmetry transformations are applied to the samples,
independently for each epoch"; the augmentation group is 2D translations and rotations about gravity). Scaling law
fitted by Huber loss on log loss with L-BFGS, hyperparameters by cross-validation (Sec. Scaling-law fit).

## Mathematical formulations
- Ansatz (Eq. `eq:scaling_law_ansatz`): $\hat L(N, D) = A/N^\alpha + B/D^\beta + E$.
- Compute-optimal loss (Eq. `eq:compute_scaling_laws`): $L^*_\text{baseline}(C) = 1.03/C^{0.268}$,
  $L^*_\text{equivariant}(C) = 0.14/C^{0.236}$.

## Architecture
Baseline: "a standard pre-LN transformer with multi-query attention", one token per mesh face, positions and
velocities through random Fourier features, no positional encoding (permutation-equivariant; Sec. Baseline
architecture, l.343-353). Equivariant: the Geometric Algebra Transformer (GATr), E(3)-equivariant dot-product attention
(Sec. Equivariant architecture, l.353-365).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | 4e5 simulated trajectories of 96 steps, 3-10 objects, 98-2160 mesh faces each (Sec. Dataset, l.330-337) | stated |
| optimizer | Adam, cosine from 5e-4; below 1e18 FLOPs repeated at 1e-3 or 2e-3, "report the better result" (Sec. Optimization, l.412-421) | stated |
| batch | 64 samples (about 3.5e5 tokens) for all experiments (l.412-421) | stated |
| stopping | "Early stopping is used in all experiments" (l.412-421) | stated |
| seeds | not stated in the sections read | unknown |
| uncertainties | 95% bootstrap intervals on the fitted coefficients (Table `tbl:confidence_intervals`) | stated |

## Published results
Fitted coefficients with 95% bootstrap intervals (Table `tbl:confidence_intervals`): compute-optimal loss prefactor F
1.03 [0.124, 1.89] baseline against 0.14 [0.0524, 0.517] equivariant; exponent gamma 0.268 [0.213, 0.284] against
0.236 [0.212, 0.267]; allocation exponent a (N* proportional to C^a) 0.294 [0.215, 0.307] against 0.678 [0.619, 0.711].
Loss lower by "approximately a factor of 2" for the equivariant model over 1e16-1e19 FLOPs (Sec. Scaling with
compute). Regression loss on a simulator task: nothing comparable with this project's metrics; no benchmarks file.

## Ambiguities and reproduction notes
1. Seeds per point are not stated, so the scatter of single runs is unknown; the conclusions rest on fitted trends.
2. Compute is counted in nominal FLOPs, not wall time ("this does not map one-to-one to real-world run time",
   Limitations, l.725-737). On this project's MPS backend wall time is what matters (E034's 166 s per epoch is
   dominated by attention over 8 tokens, E034 Setup), so the compute claim transfers only for a method that costs no
   extra wall time, such as canonicalization.
3. The group (E(3) acting on 3D meshes, augmentation by 2D translations and rotations) is far larger than HIGGS's
   (one continuous azimuthal rotation and two reflections acting on 11 of 28 columns); how the benefit scales with the
   size of the group is not studied.

## Ideas to test
- **Exact azimuthal invariance in E034 at no extra wall time (canonicalization), against augmentation.** HIGGS trains
  40 epochs over 10M rows, between the paper's regimes: augmentation closed the gap only after many epochs on small
  data, while built-in symmetry won at every compute budget. On the MLP, augmentation helped alone (E017) but not on
  top of weight decay 2e-2 (E021); E033's eight-copy mean gained +0.00094 val AUC for E028, mostly from the rotation by
  pi (+0.00059). Arm: E034 with every azimuth taken relative to the lepton's inside the network (FLAG: computes
  Delta phi), the reflections handled by averaging (card arxiv:2110.03336). Expected: unknown on HIGGS; positive by
  this paper's result 2 if the transformer has not already learned the rotation. Cost: about 30 lines, the same time per
  epoch.

## Citation

```bibtex
@Article{Brehmer2024DoesEM,
 author = {J. Brehmer and Sönke Behrends and Pim de Haan and Taco Cohen},
 booktitle = {Trans. Mach. Learn. Res.},
 journal = {ArXiv},
 title = {Does equivariance matter at scale?},
 volume = {abs/2410.23179},
 year = {2024}
}
```
