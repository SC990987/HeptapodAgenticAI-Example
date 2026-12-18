---
type: paper
id: arxiv:2410.18553
title: Optimal Equivariant Architectures from the Symmetries of Matrix-Element Likelihoods
authors: [Daniel Maître, Vishal S. Ngairangbam, Michael Spannowsky]
year: 2024
venue: null
doi: null
url: https://arxiv.org/abs/2410.18553v1
code: null
datasets: [di-Higgs to 4b vs QCD multijet (Delphes; data of Chiang et al.)]
tags: [hep, event-classification, equivariance, lorentz, longitudinal-boost, edgeconv,
  symmetry-breaking, test-used-for-validation, not-higgs-uci]
relevance: high
status: read
ingested: '2026-12-17'
version: v1
categories: [hep-ph, cs.LG, hep-ex, physics.data-an]
source_sha256: 571408f175e8ead3119870a364999316ab27b8186a3c2856e6d544414af22134
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): The Matrix-Element Method (MEM) has long been a cornerstone of data analysis in high-energy physics. It leverages theoretical knowledge of parton-level processes and symmetries to evaluate the likelihood of observed events. In parallel, the advent of geometric deep learning has enabled neural network architectures that incorporate known symmetries directly into their design, leading to more efficient learning. This paper presents a novel approach that combines MEM-inspired symmetry considerations with equivariant neural network design for particle physics analysis. Even though Lorentz invariance and permutation invariance overall reconstructed objects are the largest and most natural symmetry in the input domain, we find that they are sub-optimal in most practical search scenarios. We propose a longitudinal boost-equivariant message-passing neural network architecture that preserves relevant discrete symmetries. We present numerical studies demonstrating MEM-inspired architectures achieve new state-of-the-art performance in distinguishing di-Higgs decays to four bottom quarks from the QCD background, with enhanced sample and parameter efficiencies. This synergy between MEM and equivariant deep learning opens new directions for physics-informed architecture design, promising more powerful tools for probing physics beyond the Standard Model.

Summary: argues that the symmetry an event classifier should respect is that of the event likelihood after detector
cuts and jet clustering, which is longitudinal boosts along the beam and rotations about it, not the full Lorentz group,
and not full permutation symmetry over all objects. On di-Higgs to 4b, a longitudinal-boost-invariant EdgeConv (O(1,1)-S,
22k-293k parameters) reaches AUC 0.9652 ± 0.0002 (resonant) and 0.9165 ± 0.0005 (non-resonant), against 0.9550 ±
0.0016 and 0.9000 ± 0.0009 for a fully Lorentz-invariant LorentzNet-type network (743k), ten initializations each
(Table `tab:best_exps`, l.484-505). For HIGGS this is the main argument against exact Lorentz invariance: the
|η| < 2.5 and pT > 20 GeV cuts and the beam axis break it, as for their jets.

## Claims

- **Lorentz group is the wrong group after reconstruction** (Sec. "Continuous symmetry", l.357): jet algorithms and
  isolation are invariant under rotations about z and longitudinal boosts, and "As a group which mixes the orbits under
  longitudinal boosts and rotations along the $z$-axis, the Lorentz group is strictly larger and, hence, an incorrect
  group."
- **Fully Lorentz-invariant classifier underperforms** (Sec. "Performance", l.508): "Lorentz invariant classification
  fares poorly in either scenario compared to O(1,1)-S and O(1,1)-SV and can not match the \textsc{Spa-Net} results,
  which do not assume any continuous group equivariance." The authors attribute it (l.509) to "the assumption of an
  incorrect exact invariance in the domain and the presence of noise in the data".
- **Smaller permutation groups can be better** (l.509): for the Lorentz-invariant network, "the larger $S_4$ symmetry
  comparatively over-constrains the fibres of the target function."
- **Scalar-only updates suffice** (Sec. "Longitudinal Boost Equivariant Message Passing Neural Network", l.404): "We
  find that a scalar-only update performs just as well as the scalar-vector update".
- **Beats SPANet with fewer parameters** (l.514): "all networks with the correct continuous symmetry, regardless of the
  network size and discrete symmetry group, outperform \textsc{Spa-Net} on the full dataset."

## Methods and algorithms

- Objects: the four hardest b-tagged jets are paired into two Higgs candidates H1, H2 by a cut-based ΔR and D_hh rule;
  other jets form a class J (Sec. "Preprocessing and data representation", l.439-458). Complete graph without self loops.
- O(1,1)-S: an EdgeConv on longitudinal-boost-invariant node features h_i = (φ_i, log pT_i, log mT_i, b_i, log m_i)
  and edge features e_ij = (pT_ij, log(pT_i pT_j), Δη_ij, Δφ_ij, ΔR_ij) (l.460-461).
- O(1,1)-SV: also updates the longitudinal components (pz, E) equivariantly (Eq. `longi_lorentz`, l.418-428).
- O(1,3): a LorentzNet block fed with Minkowski norms and products; node features only (b_i, log m_i) (l.461, l.472).
- Global readout invariant under S4 or S2 x S2 of the Higgs-candidate jets.

## Architecture

Wide variants with scalar node dimensions 256, 128, 64 and narrow ones with 64, 32, 16; every MLP has two hidden
layers of the same width, ReLU (l.475). 22k-743k parameters (Table `tab:best_exps`).

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| data | di-Higgs to 4b, resonant and non-resonant, vs QCD; MadGraph 3.3.1, Pythia 8.306, Delphes 3.5.0; ≥4 b-tagged jets with pT > 40 GeV, abs(η) < 2.5 (Sec. "Dataset description", l.437) | stated |
| rows | "the full dataset and a reduced set containing 100k samples for the resonant case and 10k for the non-resonant case" (l.477); full sizes in the cited dataset paper | stated; full size not read |
| validation | "We use the test dataset as the validation set during training" (l.477) | stated: selection on the test split |
| optimizer | Adam, lr 1e-3, batch 128, lr x 0.1 after 5 epochs without validation improvement down to 1e-8, at most 100 epochs, stop after 20 epochs without improvement (l.478) | stated |
| seeds | ten random initializations per configuration (l.478; Table `tab:best_exps` caption) | stated |

## Published results

Best AUC per base architecture on the full dataset, mean ± SD over ten initializations, Table `tab:best_exps`
(l.484-505):

| architecture | signal | readout symmetry | parameters | AUC |
|---|---|---|---|---|
| O(1,1)-S | resonant | S4 | 293k | 0.9652 ± 0.0002 |
| O(1,1)-S | non-resonant | S4 | 22k | 0.9165 ± 0.0005 |
| O(1,1)-SV | resonant | S4 | 458k | 0.9653 ± 0.0001 |
| O(1,1)-SV | non-resonant | S4 | 33k | 0.9169 ± 0.0009 |
| O(1,3) (Lorentz invariant) | resonant | S2 x S2 | 743k | 0.9550 ± 0.0016 |
| O(1,3) (Lorentz invariant) | non-resonant | S2 x S2 | 743k | 0.9000 ± 0.0009 |
| SPANet (from the cited paper) | resonant / non-resonant | S_n | 37.9M / 541k | 0.961 ± 0.001 / 0.911 ± 0.001 |

The "best of all experiments" selection uses the test split that also served as validation (l.477), so the absolute
values are optimistic; the gap between the Lorentz-invariant and the longitudinal-boost-invariant networks (0.010-0.017)
is far larger than the seed spread. Not copied to `benchmarks/`: a different task.

## Ambiguities and reproduction notes

1. Test-as-validation (l.477): learning-rate decay and early stopping read the test split. Comparisons between the
   authors' own models are still informative; comparisons with SPANet's separately selected numbers are not clean.
2. The O(1,1) networks receive more inputs than the O(1,3) network (φ, pT, transverse mass, and engineered edge
   features against b-tag and mass only), which the authors call "a mandatory requirement" of the larger group
   (footnote at l.462). The comparison therefore confounds symmetry with input information.
3. The O(1,1) inputs include a cut-based Higgs-candidate pairing (ΔR windows and D_hh, l.440-456), i.e. a
   hand-engineered assignment.

## Ideas to test

- **Do not impose full Lorentz invariance on HIGGS** (negative hypothesis): the event selection (pT > 20 GeV, abs(η) <
  2.5 for the lepton and jets, Baldi et al. source l.165-170) breaks boosts exactly as here, and the missing energy has
  no longitudinal component at all. Expected effect of LorentzNet/PELICAN-style invariance: negative or nil; skip.
- **Exact symmetries that do hold in HIGGS**: rotation about the beam (all φ together), reflection φ → −φ, and beam
  reversal η → −η, the group the project already uses for symmetry copies (E017). Longitudinal boosts shift all
  rapidities together but the η cuts break them at the edges, and the per-column η scaling of the UCI file would have to
  be undone first. FLAG: an O(1,1)-S network computes Δη, Δφ, ΔR and pair pT on its edges; a user decision.

## Citation

```bibtex
@article{Maitre:2024hzp,
    author = "Maître, Daniel and Ngairangbam, Vishal S. and Spannowsky, Michael",
    title = "{Optimal equivariant architectures from the symmetries of matrix-element likelihoods}",
    eprint = "2410.18553",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    reportNumber = "IPPP/24/69",
    doi = "10.1088/2632-2153/adbab1",
    journal = "Mach. Learn. Sci. Tech.",
    volume = "6",
    number = "1",
    pages = "015059",
    year = "2025"
}
```

INSPIRE-HEP BibTeX; first author's accent written in Unicode on 2026-12-17 (the INSPIRE record writes it as LaTeX `{\^\i}`, which `labmind lit verify` reads as a different surname).
