---
type: technique
id: pairwise-physics-attention-bias-in-object-transformers
title: Pairwise physics features as attention biases in object transformers for collider
  events
tags: [transformer, attention-bias, pairwise-features, physics, invariance, event-classification,
  needs-user-decision]
sources: ['arxiv:2202.03772', 'arxiv:2211.05143', 'arxiv:2607.18022', 'arxiv:2309.01886']
status: helps
evidence: [E041-object-transformer-with-part-pair-featur, E034-transformer-over-the-six-objects-with-th,
  'script:analysis/q018_rules.py', 'script:analysis/q018_slices.py', 'script:analysis/q018_curves.py',
  'script:analysis/q018_fit_gap.py']
updated: '2026-12-19'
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
E041 against E034 (q018, 2026-12-19; validation only; HIGGS paper protocol, 10M training rows, the 500,000 validation
rows; the same transformer, width 64, depth 4, 4 heads, AdamW lr 2e-3, decay 2e-2, batch 1024, 40-epoch cosine,
seeds 1-3, read at the kept 1-epoch EMA; `analysis/q018_rules.py`). ParT's four features of the 15 object pairs (ln ΔR,
ln kT, ln z, ln m², from massless four-vectors rebuilt with the units measured in E041's Setup; pairs with the
missing energy use |Δφ| and the transverse mass), mapped by a 4-64-64-4 network to one bias per head, shared by the
four blocks:
- kept EMA-1 val AUC 0.908984 ± 0.000183 against 0.906720 ± 0.000310: +0.002264, paired by seed +0.002465, +0.001912,
  +0.002415 (SE 0.000177; paired t 12.8, df 2, p 0.006; Welch over seeds p 0.0012; paired DeLong on the validation rows
  z 14.4-18.7 per seed pair). Pre-specified as reported outside E041's rule, which is against the MLP control (E041:
  +0.012307 over E035, rule 1 supported). Predicted 0 to +0.0015, because the seven high-level columns already hold
  the chosen pair and triple masses: the bias adds more than that.
- cost: 1.097 times E034's time per epoch on MPS (180.8 against 164.8 s; the CPU step benchmark predicted 1.28),
  1.045 times its multiply-adds per event (1.680M against 1.607M), +4,740 parameters (206,597).
- training: with the bias the 1-epoch EMA peaks earlier (epochs 30-31 against 33-34) and the live val BCE turns up
  after epoch 36 (+0.00048 ± 0.00027 by epoch 40), which E034's does not within 40 epochs (`analysis/q018_curves.py`).
  At fixed weights (500,000 training rows) the gap of val over training BCE is about the same at the kept EMA-1
  (+0.0093 against +0.0097) and grows twice as much after it, from an earlier peak (+0.0064 against +0.0029 by epoch
  40; the BatchNorm MLP E035 +0.0613; `analysis/q018_fit_gap.py`): the bias speeds the fit of the training rows as
  well as of the validation rows, so a longer schedule may meet the fitting sooner than E034's would (not measured).
- where it gains (`analysis/q018_slices.py`; E041, Analysis 4): above E034 in all 152 validation slices of at least
  40,000 rows and in every seed pair (+0.00115 to +0.00420), most where the plain transformer already gains most over
  the MLPs, that is, where the high-level masses fit the event worst: m_jj deciles 8-9 +0.00420 and +0.00384, m_bb
  deciles 0-1 and 9 +0.00346 to +0.00398, no jet at the top b-tag level +0.00339 (two such jets +0.00189). It adds
  least at the W and Higgs mass peaks (m_jj decile 2 +0.00115, m_bb decile 5 +0.00146). It does not gain more where the
  given m_jj is not the untagged pair's mass, so the bias does not work by supplying the right pair mass alone.
  Signal efficiency at background efficiency 0.01 and 0.1 is +0.0037 and +0.0067 above E034's.
Scope of "helps": validation only, three seeds, with the variant chosen on the same rows (E045's rule); E041 against
E034 will not be read on test. On test, E041's three seeds averaged (E045's final model) read 0.911091, +0.0119 to
+0.0123 above each of E028's five MLPs; E034 has no test evaluation.
Not tested: the bias without the event token, other pair features (m_ij and ΔR_ij only, as arxiv:2211.05143 found
sufficient), longer schedules.
