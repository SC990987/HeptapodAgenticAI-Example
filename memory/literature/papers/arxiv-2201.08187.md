---
type: paper
id: arxiv:2201.08187
title: An Efficient Lorentz Equivariant Graph Neural Network for Jet Tagging
authors: [Shiqi Gong, Qi Meng, Jue Zhang, Huilin Qu, Congqiao Li, Sitian Qian, Weitao
    Du, Zhi-Ming Ma, Tie-Yan Liu]
year: 2022
venue: Journal of High Energy Physics 2022 (3), 1-22
doi: 10.1007/JHEP07(2022)030
url: https://arxiv.org/abs/2201.08187v6
code: https://github.com/sdogsq/LorentzNet-release
datasets: [Top tagging (1.2M training jets), Quark-gluon tagging]
tags: [hep, jet-tagging, lorentz-equivariance, minkowski-products, sample-efficiency,
  six-runs, not-higgs-uci]
relevance: medium
status: read
ingested: '2026-12-17'
version: v6
categories: [hep-ph, hep-ex]
source_sha256: ca3e720645cd21a7ca8115d1d848b3f0ce384c75d3c53915a22b622ac658c0c5
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): Deep learning methods have been increasingly adopted to study jets in particle physics. Since symmetry-preserving behavior has been shown to be an important factor for improving the performance of deep learning in many applications, Lorentz group equivariance - a fundamental spacetime symmetry for elementary particles - has recently been incorporated into a deep learning model for jet tagging. However, the design is computationally costly due to the analytic construction of high-order tensors. In this article, we introduce LorentzNet, a new symmetry-preserving deep learning model for jet tagging. The message passing of LorentzNet relies on an efficient Minkowski dot product attention. Experiments on two representative jet tagging benchmarks show that LorentzNet achieves the best tagging performance and improves significantly over existing state-of-the-art algorithms. The preservation of Lorentz symmetry also greatly improves the efficiency and generalization power of the model, allowing LorentzNet to reach highly competitive performance when trained on only a few thousand jets. Code and models are available at \url{https://github.com/sdogsq/LorentzNet-release}.

Summary: primary LorentzNet paper. A graph network over the constituents of a jet whose messages depend on the
constituents only through Minkowski norms and inner products, so the output is Lorentz invariant; the beams along z
are added as extra particles to break the symmetry to the physical one. On top tagging (1.2M training jets) AUC 0.9868
against 0.9858 for ParticleNet and 0.9819 for PFN, six runs (Table `tab1`, l.374-387); without equivariance 0.9832
(Table `table:ablation`, l.491-505). The advantage over ParticleNet shrinks with data: +0.0106 AUC at 0.5% of the
training jets, +0.0032 at 5%, +0.0010 at 100% (Table `tab12`, l.437-459). For HIGGS at 10M rows the prior's value
would be smallest, and the UCI four-vectors are known only up to per-column scale factors.

## Claims

- **Equivariance is necessary for the gain** (Sec. "Ablation study", l.508-515): replacing the invariant inputs of
  φ_e by the raw four-vectors ("LorentzNet (w/o)") "performs worse than LorentzNet, which shows the necessity of the
  Lorentz group equivariance on the tagging performance." Six runs each (Table `table:ablation` caption).
- **Sample efficiency** (abstract): "allowing LorentzNet to reach highly competitive performance when trained on only a
  few thousand jets." Shown in Table `tab12` (0.5%, 1%, 5% of the training set, six runs each).
- **ParticleNet already holds a subgroup** (Sec. "Sample Efficiency", l.465): "The inductive bias in ParticleNet is a
  subgroup symmetry of the Lorentz group, which only considers the Lorentz boosts on the $z$-axis and the rotation on
  the $x-y$ plane".

## Methods and algorithms

- Inputs (Sec. "Input layer.", l.247-252): four-momenta v_i plus scalars; "the scalars include the mass of the
  particle (i.e., $(E^i)^2-(p_x^i)^2-(p_y^i)^2-(p_z^i)^2$) or particle identification (PID) information".
- Lorentz group equivariant block (Eq. `mij`, l.256): m_ij = φ_e(h_i, h_j, ψ(‖x_i − x_j‖²), ψ(⟨x_i, x_j⟩)) with
  ψ(x) = sgn(x) log(|x| + 1); x_i updated by a weighted sum of (x_i − x_j); h_i by aggregated messages.
- Symmetry breaking: "the colliding particle beams aligned along the z-axis are added" as extra particles (Sec. "Top
  tagging.", l.340).

## Architecture

Six blocks, width 72; φ_x, φ_e, φ_h are Linear(72,72)-ReLU-BatchNorm-Linear(72,72); dropout 0.2; c = 5e-3 for top
tagging (Sec. "Implementation Details", l.322-330). 224k parameters; inference 0.34 ms per batch of 100 on a V100
against 0.19 ms for ParticleNet and 0.12 ms for PFN (Table `tab3`, l.517-541).

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| data | top tagging: 1.2M / 400k / 400k jets, up to 200 constituents, mean about 50, zero-padded (l.337-342) | stated |
| optimizer | AdamW, weight decay 0.01, batch 32 per GPU on 4 GPUs (l.325) | stated; effective batch 128 inferred |
| schedule | 35 epochs: 4 warm-up epochs to lr 1e-3, cosine warm restarts (T0 = 4, Tmult = 2) for 28 epochs, exponential decay (γ = 0.5) for the last 3 (l.325) | stated |
| selection | best validation accuracy over epochs (l.325) | stated |
| seeds | results for LorentzNet and EGNN "averaged on 6 runs" (Table `tab1` caption) | stated |
| baselines | ParticleNet, PFN and others copied from their papers (Table `tab1` caption) | stated |

## Published results

Top tagging test set, Table `tab1` (l.374-387): accuracy / AUC / 1/ε_B at ε_S = 0.3: PFN 0.932 / 0.9819 / 888 ± 17;
ParticleNet 0.940 / 0.9858 / 1615 ± 93; EGNN 0.922 / 0.9760 / 540 ± 49; LGN 0.929 / 0.9640 / 435 ± 95; LorentzNet
0.942 / 0.9868 / 2195 ± 173.

Ablation, Table `table:ablation` (l.491-505): LorentzNet (w/o equivariance) 0.934 / 0.9832 / 1105 ± 59.

Training fraction, Table `tab12` (l.437-459), AUC (six runs): 0.5%: ParticleNet 0.9687, LorentzNet 0.9793; 1%: 0.9734,
0.9812; 5%: 0.9807, 0.9839. Full data (Table `tab1`): 0.9858, 0.9868.

Not copied to `benchmarks/`: a different task.

## Ambiguities and reproduction notes

1. The "w/o" ablation feeds raw four-vectors to φ_e; it is not a tuned non-equivariant model, so +0.0036 AUC is the
   value of equivariance inside this architecture, not against the best non-equivariant one (ParticleNet is 0.0010
   below LorentzNet at full data).
2. ParticleNet's numbers at reduced fractions are the authors' own trainings ("The training strategy keeps the same as
   the experiments on the full training data", l.465); its full-data number is copied from its paper.

## Ideas to test

- **FLAG: LorentzNet over the six HIGGS objects**: computes Minkowski norms and inner products of four-vectors inside
  every block, and the particle mass as an input scalar. Three obstacles in HIGGS: (1) the UCI columns give pT (scaled
  to mean 1 per column) and η (divided by its own SD per column), so the Minkowski products are wrong by per-object
  factors unless the scales are recovered, and jets are massless in the file (no mass column); (2) the event selection
  (pT > 20 GeV, abs(η) < 2.5) and the beam axis break Lorentz invariance, which card `arxiv:2410.18553` shows costs
  0.010-0.017 AUC on an event-level task; (3) the prior's value shrinks with data (+0.0106 at 6k jets, +0.0010 at 1.2M
  here), and we have 10M rows. Expected effect: nil or negative; cost: a 6-block, width-72 graph over 6 nodes is
  cheap in arithmetic but slow per sample (0.34 ms per 100 jets on a V100 at about 50 constituents); about 300 lines.
  Ranked low.

## Citation

```bibtex
@article{Gong:2022lye,
    author = "Gong, Shiqi and Meng, Qi and Zhang, Jue and Qu, Huilin and Li, Congqiao and Qian, Sitian and Du, Weitao and Ma, Zhi-Ming and Liu, Tie-Yan",
    title = "{An efficient Lorentz equivariant graph neural network for jet tagging}",
    eprint = "2201.08187",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    doi = "10.1007/JHEP07(2022)030",
    journal = "JHEP",
    volume = "07",
    pages = "030",
    year = "2022"
}
```
