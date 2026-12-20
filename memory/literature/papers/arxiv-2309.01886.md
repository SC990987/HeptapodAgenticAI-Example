---
type: paper
id: arxiv:2309.01886
title: Reconstruction of Unstable Heavy Particles Using Deep Symmetry-Preserving Attention
  Networks
authors: [Michael James Fenton, Alexander Shmakov, Hideki Okawa, Yuji Li, Ko-Yang
    Hsiao, Shih-Chieh Hsu, Daniel Whiteson, Pierre Baldi]
year: 2024
venue: Commun Phys 7, 139 (2024)
doi: 10.1038/s42005-024-01627-4
url: https://arxiv.org/abs/2309.01886v3
code: https://github.com/Alexanders101/SPANet
datasets: ['ttH(bb) vs tt+bb semi-leptonic, MadGraph5_aMC@NLO+Pythia8+Delphes CMS
    card; 10M ttH training events']
tags: [hep, event-classification, transformer, event-token, global-object, jet-parton-assignment,
  needs-truth-labels, not-higgs-uci]
relevance: low
status: read
ingested: '2026-12-17'
version: v3
categories: [hep-ex, cs.LG, hep-ph]
source_sha256: 136e5d5f3cc2f4d3b9eb8ca2e698550637a2d45e756f475074a85c3b2f2cf9ff
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): Reconstructing unstable heavy particles requires sophisticated techniques to sift through the large number of possible permutations for assignment of detector objects to the underlying partons. Anapproach based on a generalized attention mechanism, symmetry preserving attention networks (SPA-NET), has been previously applied to top quark pair decays at the Large Hadron Collider which produce only hadronic jets. Here we extend the SPA-NET architecture to consider multiple input object types, such as leptons, as well as global event features, such as the missing transverse momentum. Inaddition, we provide regression and classification outputs to supplement the parton assignment. We explore the performance of the extended capability of SPA-NET in the context of semi-leptonic decays of top quark pairs as well as top quark pairs produced in association with a Higgs boson. We find significant improvements in the power of three representative studies: a search for ttH, a measurement of the top quark mass, and a search for a heavy Z' decaying to top quark pairs. We present ablation studies to provide insight on what the network has learned in each case.

Summary: SPA-NET is a transformer over the event's objects (jets, one lepton, and the missing transverse
momentum as an always-present global object), with one embedding per object type, no positional encoding,
and a learnable event vector whose encoded output feeds a signal-versus-background head. It is trained
jointly with a jet-parton assignment loss that needs truth matching. On ttH(bb) against tt+bb, a classifier
head trained in a second step on the SPA-NET embedding gives the best expected significance (Table 2, p.8),
reported only as significances and a ROC figure, with no AUC values. For this project the input design
(type embeddings, global object, event token) is the transferable part; the assignment pre-training is not,
because UCI HIGGS has no parton truth.

## Claims

Locations are pages of the Communications Physics version (the arXiv source is PDF only). Quotes come from
text extracted from that PDF; the overlines of tt̄ and the sub/superscripts of $E_T^{miss}$ are lost in
extraction and are written out here, and line-break hyphens are removed.

- No ordering over objects: "we omit the positional encoding to prevent introducing ordering over our input."
  (p.2, Methods, Base SPA-NET overview)
- One embedding per object type: "We accommodate these additional inputs by training individual
  position-independent embeddings for each class of input." (p.2, Input observables)
- MET as a global object: "Finally, $E_T^{miss}$ is represented using two scalar values, the magnitude and
  azimuthal angle, and is treated as an always-present jet or lepton." (p.2, Input observables)
- Event token: "We extract an event embedding from the central transformer by including a learnable event
  vector in the inputs to the transformer." (p.2, Secondary outputs)
- Heads can be trained later on a fixed network: "These tasks may additionally be learned after the main
  SPA-NET training as zE may be computed used [sic] a fixed set of SPA-NET weights and then used for other
  downstream tasks without altering the original SPA-NET." (p.2, Secondary outputs)
- Fine-tuning variant: "the signal versus background classification head is trained in a separate second
  step after the initial training is complete." (p.8, Reconstruction and background rejection)
- Fine-tuning is best: "The best separation performance comes from the fine-tuned SPA-NET model, as
  expected." (p.8, discussion of Fig. 6)
- Low-level inputs alone are weaker for a BDT: "Tests using a BDT trained on lower-level information, i.e., the
  four-vectors of the predicted lepton and jet assignments, found significantly weaker performance than these
  high-level BDTs." (p.8)
- Input representation does not matter: "training performance is unchanged within statistical uncertainties
  when representing particles using {M, pT, η, ϕ} or {px, py, pz, E} 4-vector representations." (p.7,
  Ablation studies)
- Explicit azimuthal invariance helps only for small training sets: "Figure 5a shows that employing the
  invariant attention mechanism improves performance for small datasets, but does not lead to higher overall
  performance." (p.7, Ablation studies; Fig. 5 caption: 16 trainings per dataset size)
- It does speed up training: "We see that the invariant attention significantly reduces the number of updates
  needed to train the network." (p.7)
- Its cost: "The trade-off of this regime is to make each network larger and more memory intensive, as the
  inputs must now be represented as pairwise matrices of features instead of simple vectors." (p.7)
- The plain network learns the symmetry approximately: "We find that in 41% of test events, the difference in
  the marginal probabilities is <1% and 84% of all events have a difference of less than 5%." (p.7; events
  rotated in ϕ and/or mirrored across the beam axis)

## Methods and algorithms

- Base SPA-NET (p.2): per-object embedding, a central transformer encoder without positional encoding, one
  transformer branch per resonance particle, and a symmetric tensor attention layer that outputs a joint
  distribution over jet assignments (defined in their earlier work, not read).
- Extensions (p.2): type-specific embeddings; jets as {M, pT, η, sin ϕ, cos ϕ, b-tag}; leptons as
  {M, pT, η, sin ϕ, cos ϕ, flavor}; $E_T^{miss}$ as {magnitude, azimuth}, shared through the central
  transformer but excluded from the assignment branches; a learnable event vector $E_E$ appended to the
  embedded inputs; its encoded output $z_E$ feeds feed-forward heads for signal-versus-background
  classification and for regressions.
- Loss (Eq. 1, p.2): $L = \alpha_{reco} L_{reconstruction} + \alpha_{clas} L_{classification} + \alpha_{regr} L_{regression}$.
- Signal-versus-background variants (p.8): "SPA-NET Pretraining" (the head trained jointly with the
  assignment loss), "SPA-NET Fine-tuning" (the head trained in a second step on the same embeddings and
  central transformer), and BDTs (XGBoost) on high-level reconstructed variables (Supplementary Table 2,
  ATLAS definitions) for each reconstruction method: KLFitter, a permutation DNN (PDNN) and SPA-NET.
- Invariant-attention ablation (p.7): pairwise differences of ϕ and η between all jet pairs, following a
  covariant transformer from the literature; not used for the main results.

## Architecture

- Layer sizes, depth and heads: taken from their previous work (ref. 16 of the paper, p.4), not given in this
  paper (unknown here).
- Physics quantities computed inside the model: none in the default network (per-object inputs only; sin ϕ and
  cos ϕ are a per-feature re-encoding of ϕ). The invariant-attention ablation computes pairwise Δϕ and Δη
  (p.7). The SPA-NET+BDT variant uses reconstructed high-level variables (masses and similar; Supplementary
  Table 2, not read).

## Training protocol and hyperparameters

- Simulation (stated, p.4): √s = 13 TeV, MadGraph5_aMC@NLO v3.2.0, Pythia 8.2, Delphes 3.4.2 with the default
  CMS card; anti-kT R = 0.5 jets with pT > 25 GeV and |η| < 2.5; leptons with the same pT and η cuts; no
  $E_T^{miss}$ cut.
- Selection (stated, p.4): exactly one electron or muon and at least four jets with at least two b-tags; ttH
  additionally at least six jets.
- Signal training data (stated, p.4): "Training of SPA-NET is performed using 10M ttH events with at least two
  b-tagged jet, while the final measurement is performed using a distinct sample where 0.2M of 1.1M events
  satisfy the more stringent requirement of containing least four b-tagged jets."
- Background (stated, p.4): "of the 1.3M events generated, 0.2M survive the event selection." Which
  background events trained the classifier heads, and how the classes were balanced: unknown.
- Truth matching (stated, p.4): exclusive ΔR < 0.4 between jets and decay products; required for the
  assignment loss.
- Objects per event (inferred from Table 1's jet-multiplicity bins, p.4): 6 to at least 8 jets for ttH,
  plus one lepton and $E_T^{miss}$.
- Optimizer, learning rate, batch size, epochs: reused from their previous work (stated that they are reused,
  p.4; values unknown here).
- Budget (stated, p.4): "Each model was trained for a period of 24 hours on this machine, as we have found that
  to be sufficient time for models to converge in training and validation loss." Machine: AMD EPYC 7502 and
  4 NVIDIA RTX 3090.
- Seeds: unknown for Table 2 (no uncertainties given); 16 trainings per dataset size in Fig. 5 (p.7 caption).

## Published results

- Table 2 (p.8), ttH(bb) against tt+bb, expected Run 2 (Run 3) results from an Asimov fit (pyhf), Run 2:
  140 fb⁻¹, 5 bins, 10% systematic; Run 3: 300 fb⁻¹, 8 bins, 7% systematic (p.8). Columns: signal
  significance; upper cross-section limit [pb]; upper signal-strength limit. No uncertainties, number of
  runs not stated.
  - KLFitter BDT: 2.4σ (4.1σ); 0.426 (0.248); 0.840 (0.489)
  - PDNN BDT: 2.4σ (4.1σ); 0.421 (0.246); 0.831 (0.486)
  - SPA-NET BDT: 3.0σ (5.2σ); 0.340 (0.196); 0.671 (0.387)
  - SPA-NET pretraining: 2.7σ (4.8σ); 0.371 (0.214); 0.732 (0.423)
  - SPA-NET fine-tuning: 3.1σ (5.7σ); 0.332 (0.179); 0.655 (0.353)
- Fig. 6 (p.8): ROC curves of the same classifiers; no AUC values in the text or caption.
- Table 1 (p.4), ttH, all events, all jet multiplicities: complete-event reconstruction efficiency SPA-NET 40%,
  PDNN 31%, KLFitter 21%.
- Speed (p.6): "SPA-NET averages 705 (852) events per second on a CPU, and 4407 (3534) events per second on a
  GPU" for tt (ttH), inference including pre-initialization.
- Not used: the AUC values in Supplementary Fig. 2 (p.15) are for the Z′ analysis's per-event reconstruction
  scores, not for the ttH classifier.

## Ambiguities and reproduction notes

1. The classifier results are significances, not AUCs, with no seeds or uncertainties, so the size of the
   gain over the BDT baselines cannot be put on our AUC scale.
2. Whether the central transformer is frozen in "fine-tuning": the p.8 text says only that the head is
   trained in a second step; p.2 says heads "may" be trained on a fixed set of SPA-NET weights. Inferred:
   frozen, not confirmed.
3. Signal training uses 10M ttH events (p.4) while only 0.2M tt+bb events pass the selection (p.4); the
   sampling or weighting used for the classifier heads is not given in the main text.
4. Hyperparameters are deferred to their previous work, which was not read.

## Ideas to test

1. Object transformer with type embeddings and an event token (p.2 design): our lepton, MET and four jets as
   tokens, each type with its own embedding (MET as an always-present object), and a learnable event token
   for the head; the 7 high-level features enter as another global token or at the head. Expected effect:
   unknown, since this paper gives no AUC and no comparison with an MLP on the same inputs. The assignment
   loss cannot be used: UCI HIGGS has no parton truth.
2. Explicit azimuthal invariance: Fig. 5a (p.7) shows gains only for small training sets and none at full
   size, so expect about zero at 10M rows; it may cut the number of updates (Fig. 5b). The ablation computes
   pairwise Δϕ and Δη (flag for the user).

## Citation

```bibtex
@article{Fenton:2023ikr,
    author = "Fenton, Michael James and Shmakov, Alexander and Okawa, Hideki and Li, Yuji and Hsiao, Ko-Yang and Hsu, Shih-Chieh and Whiteson, Daniel and Baldi, Pierre",
    title = "{Reconstruction of unstable heavy particles using deep symmetry-preserving attention networks}",
    eprint = "2309.01886",
    archivePrefix = "arXiv",
    primaryClass = "hep-ex",
    doi = "10.1038/s42005-024-01627-4",
    journal = "Commun. Phys.",
    volume = "7",
    number = "1",
    pages = "139",
    year = "2024"
}
```

Card year set from 2023 (arXiv) to 2024 on 2026-12-19 to match the venue (Commun. Phys. 7, 139, 2024) and the BibTeX
entry; the key keeps the year INSPIRE assigned.
