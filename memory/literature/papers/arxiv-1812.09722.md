---
type: paper
id: arxiv:1812.09722
title: 'Lorentz Boost Networks: Autonomous Physics-Inspired Feature Engineering'
authors: [Martin Erdmann, Erik Geiser, Yannik Rath, Marcel Rieger]
year: 2018
venue: JINST 14 (2019) P06006
doi: 10.1088/1748-0221/14/06/P06006
url: https://arxiv.org/abs/1812.09722v1
code: null
datasets: ['ttH(bb) vs ttbb, semi-leptonic, Pythia+Delphes CMS, 1M events']
tags: [hep, event-classification, lorentz-boost, learned-rest-frames, eight-objects,
  numbers-in-figures-only, not-higgs-uci]
relevance: medium
status: read
ingested: '2026-12-17'
version: v1
categories: [hep-ex, hep-ph]
source_sha256: ecea30517609dca0a39f525fed273f98c9cce8f1c37054129dc8e330bc97f0b9
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): We present a two-stage neural network architecture that enables a fully autonomous and comprehensive characterization of collision events by exclusively exploiting the four momenta of final-state particles. We refer to the first stage of the architecture as Lorentz Boost Network (LBN). The LBN allows the creation of particle combinations representing rest frames. The LBN also enables the formation of further composite particles, which are then transformed into said rest frames by Lorentz transformation. The properties of the composite, transformed particles are compiled in the form of characteristic variables that serve as input for a subsequent network. This second network has to be configured for a specific analysis task such as the separation of signal and background events. Using the example of the classification of ttH and ttbb events, we compare the separation power of the LBN approach with that of domain-unspecific deep neural networks (DNN). We observe leading performance with the LBN, even though we provide the DNNs with extensive additional input information beyond the particle four momenta. Furthermore, we demonstrate that the LBN forms physically meaningful particle combinations and autonomously generates suitable characteristic variables.

Summary: the closest published setting to HIGGS among the architecture papers read: an event of eight four-vectors
(lepton, neutrino rebuilt from missing energy with the W-mass constraint, six jets) from semi-leptonic ttbar-like
processes, 800k training events. The LBN learns M linear combinations of the input four-vectors as composite
particles and M as rest frames, boosts each particle into its frame, and computes E, pT, η, φ, m and pairwise
cos(angle) of the boosted particles as inputs to an 8 x 1024 MLP. The text reports that LBN+NN beats MLPs on the same
four-vectors, on 26 high-level variables, and on both, for generator ordering and for pT ordering (Sec. "Benchmarks
of network performance", l.440-456), but every AUC value is only in Fig. `perf_comparison`: no number can be quoted.

## Claims

- **LBN beats DNNs on the same and on richer inputs** (Sec. "Benchmarks of network performance", l.442): with
  generator ordering, "the 'DNN low' setup already achieves results equivalent to the combination of low-level and
  high-level variables ('DNN combined'). However, both setups are unable to match the 'LBN low' result."
- **pT ordering costs every network** (l.448): "this alternative order consistently reduces the ROC AUC score of all
  networks."
- **With pT ordering the DNN ranking follows the classic pattern** (l.452): "the best results are achieved using the
  combination of high- and low-level variables, followed by only high-level variables ... whereas the DNN exhibits the
  weakest performance with only low-level information."
- **Stable training** (l.416): "For the LBN, the training runs achieve stable results since there are only minor
  variations in the resulting ROC AUC."

## Methods and algorithms

- Combinations (Sec. "Combinations", l.163-195): M particle and M rest-frame four-vectors as linear combinations of
  the N input four-vectors with trained non-negative weights.
- Lorentz transformation (l.195-252): each combined particle boosted into its rest frame.
- Feature extraction (l.252-277; Table `tab:network-parameters` caption, l.749): "The generic mappings in LBN feature
  extraction layer create $E, p_T, \eta, \phi, m$, and pairwise $\cos(\varphi)$."
- Downstream MLP: 8 layers of 1024 ELU units with batch normalization (Table `tab:network-parameters`, l.741-764).

## Architecture

LBN with M = 13 (generator ordering) or 16 (pT ordering) particles and rest frames, followed by 8 x 1024 ELU with
batch normalization; DNN baselines 8 x 1024 (low-level, combined) or 4 x 512 (high-level) (Table
`tab:network-parameters`, l.741-764).

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| data | ttH(bb) vs ttbb at 13 TeV, Pythia 8.226, Delphes CMS card; ≥6 jets with pT > 25 GeV, abs(η) < 2.4; one lepton pT > 20 GeV, abs(η) < 2.1; all partons matched to jets (l.295-344) | stated |
| neutrino | transverse momentum from missing energy, pz from the W-mass constraint at 80.4 GeV (l.325) | stated |
| rows | "A total of $10^6$ events remain ... divided into training and validation datasets at a ratio of $80:20$" (l.345) | stated; no separate test split stated |
| optimizer | Adam, β = (0.9, 0.999), lr 1e-4, L2 1e-4, batch normalization (Table `tab:network-parameters` caption, l.744-748) | stated; batch size and epochs unknown |
| search | 346 LBN+NN runs and "a similar amount" for the DNNs (l.400) | stated |
| ordering | generator-matched slots, or jets sorted by pT then lepton and neutrino (l.411, l.446) | stated |

## Published results

ROC AUC only as distributions over the hyperparameter scans in Fig. `perf_comparison` (a: generator ordering, b: pT
ordering), l.418-438. The text gives the ranking, no values. Not copied to `benchmarks/`.

## Ambiguities and reproduction notes

1. No numeric AUCs in the text; the size of LBN's margin over the 8 x 1024 DNN cannot be stated.
2. Generator-matched ordering uses truth information unavailable in data; only the pT-ordered comparison is realistic.
3. Selection on the 20% validation split with no separate test split (l.345); the best of 346 runs is reported, so the
   reported best values carry selection bias for both LBN and DNN.

## Ideas to test

- **FLAG: LBN front end on the six HIGGS objects**: it computes boosts into learned rest frames and invariant masses,
  pT, η, φ and pairwise angles of learned composites, i.e. physics quantities that TASK.md's ban on new
  hand-engineered inputs is meant to cover, and it needs proper four-vectors (UCI columns are scaled per column, and
  the neutrino pz is not in the file; HIGGS's m_lv uses it internally). No variant without the physics mappings is
  reported. The closest in-scope analogue is our MLP itself, which already sees m_jj ... m_wwbb. Expected effect:
  unknown; cost: about 200 lines and a units-recovery step. Ranked low.
- **Object order matters for MLPs** (l.448): with pT ordering every network lost AUC relative to truth-matched slots.
  In UCI HIGGS the four jet slots are neither pT- nor energy-ordered under per-slot scales inferred from the cuts (our
  check on 1M training rows: jet1 above jet2 in 74% of rows), so the slot order is some other fixed rule; a
  permutation-invariant jet encoder would discard whatever that rule encodes unless slot embeddings are kept.

## Citation

```bibtex
@article{Erdmann:2018shi,
    author = "Erdmann, M. and Geiser, E. and Rath, Y. and Rieger, M.",
    title = "{Lorentz Boost Networks: Autonomous Physics-Inspired Feature Engineering}",
    eprint = "1812.09722",
    archivePrefix = "arXiv",
    primaryClass = "hep-ex",
    doi = "10.1088/1748-0221/14/06/P06006",
    journal = "JINST",
    volume = "14",
    number = "06",
    pages = "P06006",
    year = "2019"
}
```
