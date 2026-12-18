---
type: paper
id: arxiv:2411.00446
title: A Lorentz-Equivariant Transformer for All of the LHC
authors: [Johann Brehmer, Víctor Bresó, Pim de Haan, Tilman Plehn, Huilin Qu, Jonas
    Spinner, Jesse Thaler]
year: 2024
venue: SciPost Phys. 19, 108 (2025)
doi: 10.21468/SciPostPhys.19.4.108
url: https://arxiv.org/abs/2411.00446v3
code: null
datasets: [Top tagging (1.2M training jets), 'JetClass (2M, 10M, 100M jets)']
tags: [hep, jet-tagging, lorentz-equivariance, geometric-algebra, transformer, symmetry-breaking,
  pelican, data-scaling, not-higgs-uci]
relevance: medium
status: read
ingested: '2026-12-17'
version: v3
categories: [hep-ph, cs.LG, hep-ex]
source_sha256: 2aac84e678d86efe166b48534ce153cafb1a4a183e5ec2e1609fdd3ce2804458
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): We show that the Lorentz-Equivariant Geometric Algebra Transformer (L-GATr) yields state-of-the-art performance for a wide range of machine learning tasks at the Large Hadron Collider. L-GATr represents data in a geometric algebra over space-time and is equivariant under Lorentz transformations. The underlying architecture is a versatile and scalable transformer, which is able to break symmetries if needed. We demonstrate the power of L-GATr for amplitude regression and jet classification, and then benchmark it as the first Lorentz-equivariant generative network. For all three LHC tasks, we find significant improvements over previous architectures.

Summary: read for jet tagging and symmetry breaking only (Secs. "Breaking Lorentz Symmetry", l.811-826, "L-GATr for
Jet Tagging", l.923-1080, App. "Jet Tagging", l.1427-1462). L-GATr is a transformer whose tokens are multivectors of
the spacetime geometric algebra, built from each particle's four-momentum; reference multivectors (beam axis, time
direction) appended as extra tokens break the Lorentz group to the physical subgroup. Without them, top-tagging AUC is
0.9846 ± 0.0002; with them 0.9870 ± 0.0001 (Table `tab:symbreak_comparison`, l.985-1008). It also tabulates the top
tagging landscape in one table (PFN 0.9819, ParticleNet 0.9858, ParT 0.9858, LorentzNet 0.9868, PELICAN 0.9870 ±
0.0001, L-GATr 0.9870 ± 0.0001; Table `tab:toptagging`, l.939-966) and JetClass size scaling (Table
`tab:jctaggingfrac`, l.1061-1090). For HIGGS: exact Lorentz symmetry must be broken to the beam's subgroup to work,
and the gains are measured on hundreds of constituents with true four-vectors.

## Claims

- **Unbroken Lorentz symmetry hurts** (Sec. "Breaking Lorentz Symmetry", l.814): "If this partial symmetry breaking is
  not accounted for when applying a Lorentz-equivariant architecture, performance can degrade significantly."
- **Partial breaking beats full breaking** (l.817): reference vectors let the network tune the breaking, and "this
  strategy produces better results than a network where the symmetry is completely broken." The table compares
  breaking schemes; a fully non-equivariant L-GATr is not in Table `tab:symbreak_comparison`.
- **Beam and time references both matter** (Sec. "Top tagging", l.982): "including both the beam direction and the
  time reference significantly contributes to boosting the tagging performance."
- **Two breaking sources at the LHC** (l.819): the beam direction (breaking to rotations around and boosts along the
  beam axis) and the detector setup (breaking boosts), handled by x_12^B = 1 and x^V = (1, 0, 0, 0).

## Methods and algorithms

- Inputs: each particle's four-momentum embedded as the vector part of a multivector, scaled by 20 GeV (App. "Jet
  Tagging", l.1455); optional scalar channels with pT, E, ΔR (l.823).
- Equivariant linear maps, geometric bilinears, and attention built on the invariant inner product of multivectors
  (Sec. "Constructing a Lorentz-Equivariant Architecture"; not re-read here).
- Reference multivectors as extra tokens: beam (x_12^B = 1 or x_3^V = ±1) and time (x_0^V = 1) (l.819-821, l.982).

## Architecture

Top tagging (Table `tab:top_build`, l.1430-1451): 12 blocks, 32 scalar and 16 multivector channels, 8 heads, 1.1M
parameters; Lion optimizer, lr 3e-4, batch 128, cosine annealing, weight decay 0.2, 200k iterations. JetClass: same
network, 1M iterations at batch 512 on 100M jets (l.1457).

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| top tagging data | 2M jets, pT 550-650 GeV, 1.2 / 0.4 / 0.4M split (l.927-931) | stated |
| optimizer | Lion, lr 3e-4, weight decay 0.2, batch 128, cosine schedule, 2e5 iterations (Table `tab:top_build`) | stated |
| seeds | top tagging: "mean and standard deviation of five random seeds" (Table `tab:toptagging` caption); symmetry-breaking table: three seeds (Table `tab:symbreak_comparison` caption) | stated |
| baselines | copied from published results (table captions) | stated |
| JetClass | 1M iterations, batch 512; baselines' numbers from their papers (Table `tab:jctaggingfrac` caption) | stated |

## Published results

Top tagging, Table `tab:toptagging` (l.939-966), accuracy / AUC (five seeds for L-GATr; others as published): PFN
0.932 / 0.9819; ParticleNet 0.940 / 0.9858; ParT 0.940 / 0.9858; MIParT 0.942 / 0.9868; LorentzNet 0.942 / 0.9868;
CGENN 0.942 / 0.9869; PELICAN 0.9426 ± 0.0002 / 0.9870 ± 0.0001; L-GATr 0.9423 ± 0.0002 / 0.9870 ± 0.0001;
fine-tuned from JetClass: ParT-f.t. 0.944 / 0.9877, L-GATr-f.t. 0.9446 ± 0.0002 / 0.98793 ± 0.00001.

Symmetry breaking on top tagging, three seeds, Table `tab:symbreak_comparison` (l.985-1008), AUC: no reference
vectors, no extra features 0.9846 ± 0.0002; beam only (x_3^V = ±1) 0.9854 ± 0.0005; time only 0.9865 ± 0.0001; no
references but extra pT, E, ΔR scalars 0.9869 ± 0.0001; beam bivector and time as tokens (default) 0.9870 ± 0.0001.

JetClass, Table `tab:jctaggingfrac` (l.1061-1090), accuracy / AUC: L-GATr 2M 0.839 / 0.9842, 10M 0.859 / 0.9875,
100M 0.866 / 0.9885; ParT (from its paper) 2M 0.836 / 0.9834, 10M 0.850 / 0.9860, 100M 0.861 / 0.9877.

Not copied to `benchmarks/`: a different task.

## Ambiguities and reproduction notes

1. Baseline numbers are copied from each model's paper with different seeds and selection; only L-GATr and the
   symmetry-breaking rows were run here.
2. The extra-feature row without reference vectors (0.9869) shows that hand-computed pT, E, ΔR scalars break the
   symmetry about as well as reference tokens; the paper's default does not use them.
3. Training cost is not tabulated in the sections read.

## Ideas to test

- **FLAG: L-GATr over the six HIGGS objects**: computes Minkowski inner products and geometric products of four-vectors
  inside every layer. As for LorentzNet (card `arxiv:2201.08187`), the UCI file gives the four-vectors only up to
  per-column scale factors (pT per column scaled to mean 1, η per column divided by its SD, massless jets), and the
  symmetry must be broken to the beam's subgroup (beam and time tokens) to avoid a loss (here −0.0024 AUC without
  them). Expected effect at 10M rows over a strong MLP: unknown, probably small; at 1.2M top-tagging jets the whole
  equivariant family (LorentzNet, PELICAN, L-GATr) sits within 0.0002 AUC of each other and 0.0012 above
  ParticleNet/ParT. Cost: 12 blocks of geometric-algebra attention over 6 + 2 tokens; per-event arithmetic several
  times our MLP (not measured); about 1,000 lines unless the authors' library is used. Ranked low.
- **Data scaling**: L-GATr gains less from 10M → 100M jets (+0.0010 AUC) than ParT (+0.0017), consistent with a prior
  that matters most at small data.

## Citation

```bibtex
@article{Brehmer:2024yqw,
    author = "Brehmer, Johann and Bres{\'o}, V{\'\i}ctor and de Haan, Pim and Plehn, Tilman and Qu, Huilin and Spinner, Jonas and Thaler, Jesse",
    title = "{A Lorentz-equivariant transformer for all of the LHC}",
    eprint = "2411.00446",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    reportNumber = "MIT-CTP/5802",
    doi = "10.21468/SciPostPhys.19.4.108",
    journal = "SciPost Phys.",
    volume = "19",
    number = "4",
    pages = "108",
    year = "2025"
}
```
