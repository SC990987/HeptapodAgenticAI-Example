---
type: technique
id: pairwise-physics-attention-bias-in-object-transformers
title: Pairwise physics features as attention biases in object transformers for collider
  events
tags: [transformer, attention-bias, pairwise-features, physics, invariance, event-classification,
  needs-user-decision]
sources: ['arxiv:2202.03772', 'arxiv:2211.05143', 'arxiv:2607.18022', 'arxiv:2309.01886']
status: untested
evidence: []
updated: '2026-12-17'
---

## What it is
A transformer over the particles or reconstructed objects of an event, in which a matrix of physics quantities
computed for every pair of objects (angular distance, invariant mass, kT, momentum fraction) is embedded and added to
the attention logits, so that each attention weight depends on the pair's kinematics as well as on the two token
embeddings. The same pair features can instead be edge features of a graph network. A variant without the bias
("plain") is the same transformer with ordinary attention.

For this project the pair features are new hand-engineered inputs, which TASK.md excludes: using them is the user's
decision. They also need four-vectors, which the UCI columns give only up to per-column scale factors.

## Formulation
- ParT (arxiv:2202.03772, Eq. `interaction`, l.284-290): for objects a, b, Δ = sqrt((y_a − y_b)² + (φ_a − φ_b)²),
  kT = min(pT,a, pT,b) Δ, z = min(pT,a, pT,b)/(pT,a + pT,b), m² = (E_a + E_b)² − ‖p_a + p_b‖², logarithms taken;
  P-MHA = SoftMax(QKᵀ/√d_k + U)V with U from a pointwise convolution over the pair features, shared by all particle
  attention blocks (l.292-298).
- Event-level variants: m_ij and ΔR_ij in the bias or as edges, optionally an "SM interaction matrix" of couplings
  between object types (arxiv:2211.05143); e_ij = [ΔR, log kT, log z, log|m²|] plus charge product, Δη, Δφ
  (arxiv:2607.18022, Eq. `edge_core`, l.913-915).
- Exact azimuthal invariance through the attention: rotary encoding of φ so that attention depends on Δφ only
  (arxiv:2607.18022, l.907-911), or pairwise Δφ, Δη matrices (arxiv:2309.01886, p.7).

## Reported effects
None of these is on HIGGS; all compare the bias with the same transformer without it unless noted.

| comparison | reported effect | setting | source |
|---|---|---|---|
| ParT vs ParT (plain) | accuracy 0.861 vs 0.849, AUC 0.9877 vs 0.9859 | JetClass, 100M training jets, up to about 100 particles, one training each | arxiv:2202.03772, `tab:jet-class`, l.320-343 |
| ParT_int vs ParT (m_ij, ΔR_ij) | pooled AUC 0.8469 vs 0.8236 | 4-top vs ttbar+X, 48k training events, up to about 20 objects, three runs | arxiv:2211.05143, `table:3_50k`, l.616-640 |
| PN_int vs PN (edges) | pooled AUC 0.8436 vs 0.8257 | same | arxiv:2211.05143, `table:3_50k`, l.616-640 |
| plain ParT vs FCN on the same objects | 0 to +0.015 AUC per background | same | arxiv:2211.05143, `table:1`, l.551-612 |
| ParT (with bias) vs MPNN (no pair features) | test AUC 0.7986 vs 0.7794 at full data | ttH multilepton vs ttW/ttZ, about 475k training events, up to 14 objects, five seeds | arxiv:2607.18022, `tab:scaling`(a), l.1715-1735 |
| MPNN+RoPE vs MPNN (Δφ only) | 0.7859 vs 0.7794 at full data; 0.7612 vs 0.7542 at 10% | same | arxiv:2607.18022, `tab:scaling`(a), l.1715-1735 |
| invariant (Δφ, Δη) attention vs plain | better only for small training sets; same at full size; fewer updates to converge | semi-leptonic ttbar reconstruction, 16 trainings per size | arxiv:2309.01886, Fig. 5, p.7 |

Notes on the table:
- In arxiv:2211.05143 the gain "was saturated by the inclusion of only $m_{ij}$ and $\Delta R_{ij}$" (l.406).
- arxiv:2607.18022 reports no ParT without the bias, so its ParT−MPNN gap mixes the bias with other architecture
  differences.
- The ParT authors stress that the bias adds no information, since the pair features derive from four-vectors already
  given per particle (arxiv:2202.03772, l.392). The gain is one of inductive bias, not of information.

## Implementation notes
- HIGGS has 6 objects (lepton, MET, 4 jets), so the pair matrix is 6×6 and the quadratic cost is negligible; the
  ParT authors measure 30% more FLOPs than plain ParT at about 100 particles (arxiv:2202.03772, l.423).
- The UCI columns give pT and every mass only up to a per-column scale factor, and the six φ columns share one factor
  of about π/1.7425 (checked on 1M training rows, 2026-12-17, literature scan for objective 2). Pair masses need
  these factors first; ΔR needs the η and φ factors only.
- The 7 high-level HIGGS columns are already physically chosen pair and multi-object masses (m_jj, m_jjj, m_lν,
  m_jlν, m_bb, m_Wbb, m_WWbb), so part of what the bias provides in these papers is already an input here.
- A model without any computed pair quantity (plain transformer, set model, MPNN on per-object inputs) avoids the
  TASK.md question entirely; arxiv:2211.05143 suggests that such a model alone gains little over a fully connected
  network on the same objects.

## Our results
None yet.
