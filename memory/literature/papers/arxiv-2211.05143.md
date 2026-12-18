---
type: paper
id: arxiv:2211.05143
title: 'Attention to the strengths of physical interactions: Transformer and graph-based
  event classification for particle physics experiments'
authors: [Luc Builtjes, Sascha Caron, Polina Moskvitina, Clara Nellist, Roberto Ruiz
    de Austri, Rob Verheyen, Zhongyi Zhang]
year: 2022
venue: SciPost Phys. 19, 028 (2025)
doi: 10.21468/SciPostPhys.19.1.028
url: https://arxiv.org/abs/2211.05143v4
code: null
datasets: ['4-top vs ttbar+X (Dark Machines format), 302,072 events']
tags: [hep, event-classification, particle-transformer, particlenet, pairwise-features,
  physics-features, small-data, not-higgs-uci]
relevance: high
status: read
ingested: '2026-12-17'
version: v4
categories: [hep-ph, hep-ex]
source_sha256: bdb5614bd86a9da607dae6c46404f35c233d2b9ab3702a406b44766344e6ade8
bibtex_source: arxiv
---

## TL;DR

> Abstract (verbatim): A major task in particle physics is the measurement of rare signal processes. Even modest improvements in background rejection, at a fixed signal efficiency, can significantly enhance the measurement sensitivity. Building on prior research by others that incorporated physical symmetries into neural networks, this work extends those ideas to include additional physics-motivated features. Specifically, we introduce energy-dependent particle interaction strengths, derived from leading-order SM predictions, into modern deep learning architectures, including Transformer Architectures (Particle Transformer), and Graph Neural Networks (Particle Net). These interaction strengths, represented as the SM interaction matrix, are incorporated into the attention matrix (transformers) and edges (graphs). Our results in event classification show that the integration of all physics-motivated features improves background rejection by $10\%-40\%$ over baseline models, with an additional gain of up to $9\%$ due to the SM interaction matrix. This study also provides one of the broadest comparisons of event classifiers to date, demonstrating how various architectures perform across this task. A simplified statistical analysis demonstrates that these enhanced architectures yield significant improvements in signal significance compared to a graph network baseline.

Summary: event-level classification of four-top production against ttbar+h, +W, +WW, +Z with up to about 20 objects
per event, 48k training events in the main tables, three runs per model. Without pairwise physics inputs, ParticleNet
(PN) and Particle Transformer (ParT) are within 0.01 AUC of a fully connected network (FCN) on most backgrounds (Table
`table:1`, l.551-612). The gains come from pairwise invariant masses and ΔR fed into the edges or the attention bias
(4-top overall: ParT 0.8236 → 0.8469 with m_ij and ΔR_ij → 0.8527 with the SM interaction matrix; Table `table:3_50k`,
l.616-640). For HIGGS this says that the architecture alone gives little over an MLP on the same objects; the gain is in
the computed pair masses, which TASK.md excludes as new hand-engineered inputs and which our 7 high-level columns
partly already carry.

## Claims

- **Pairwise masses and distances saturate the gain** (Sec. "Pairwise kinematic features based on four-vectors",
  l.406): "it was found that for all architectures the performance was saturated by the inclusion of only $m_{ij}$
  and $\Delta R_{ij}$. Furthermore, the BDT results also indicated that pairwise invariant masses provided the biggest
  gain in performance."
- **SM interaction matrix adds up to 9%** (Sec. "A search for 4-top production", l.646): "the PN and ParT
  architectures show improvements of up to 9\% when comparing models labeled `int.' (which include pairwise features)
  to models labeled `int. SM' (which additionally incorporate the SM interaction matrix)." The 9% is in background
  rejection, not AUC.
- **Data scaling flattens** (l.536): "beyond a certain point, the rate of improvement in AUC scores begins to
  plateau"; PN and ParT "demonstrate a steeper ascent in AUC scores with fewer data, indicating better data
  efficiency" (l.538). Shown only in a figure (`fig:auc_10m`), no table.
- **FCN degrades on sparse padded inputs** (Sec. "Fully connected network", l.197): "the performance of the FCN was
  found to generally deteriorate when applied to large, sparse input data."

## Methods and algorithms

- Pairwise features enter through a learned embedding U_ij: in PN, x_i' = (1/k) Σ_{j∈N(i)} FCN(x_i, x_j − x_i +
  U_ij) (Eq. `pn-update-int`); in ParT, Attention = SoftMax(QK^T/√d + U)V (Eq. `part-attention-int`), U reduced from
  N x N x F to N x N by a 1D convolution over F (l.396-402).
- SM interaction matrices (Sec. "Pairwise kinematic features and the Standard Model Interaction Matrix",
  l.410-479): [1] 0/1 for leading-order pairs by object type; [2] fixed couplings by type; [3] energy-dependent running
  couplings. All three are fixed functions of object types (and, for [3], pair energies).
- ParT classification: a class token; its output goes to an FCN that "also receives $E_T^{\text{miss}}$ and
  $\phi_{E_T^{\text{miss}}}$" (l.291), i.e. a global quantity concatenated at the head.
- Set Transformer variant (SetT) and focal loss variant (FL) also tested.

## Architecture

- FCN (App. "FCN", l.921-957; Sec. "Fully connected network", l.187-201): Optuna-tuned, 13 hidden layers of 16-1017
  units, ReLU, dropout 0.5 after the first three layers, Adam lr 1e-3, batch 32, early stopping.
- PN and ParT: hyperparameters of the original jet-tagging papers ("a hyperparameter scan over the ParT architecture
  did not result in significant differences", l.293).
- Inputs (Table `tab:1dcnn`, l.233): per object E, pT, η, φ and type tags; "FCNs and BDTs use the same variables, but
  limit the information to the four-momentum components ... only 12 objects are used for FCNs and BDTs. For BDTs,
  MLPs, and CNNs, the information is ordered by the $p_T$."

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| task | 4-top signal vs ttbar+h, +W, +WW, +Z; Dark Machines event format (l.142-150) | stated |
| rows | 302,072 events, 80/10/10 train/validation/test (l.155-156); main tables use a 48k training subset, appendix tables the 240k full training set (l.544, l.648) | stated |
| per-object inputs | E, pT (MeV), η, φ, object type; MET and its φ (l.146-150) | stated |
| padding | "zero-padded to match the largest number of objects" (l.155) | stated |
| optimizer | FCN: Adam default betas, lr 1e-3, batch 32 (l.195, App. FCN); PN/ParT: original papers' recipes | stated / inferred from l.293 |
| stopping | early stopping on validation (FCN l.199) | stated; patience unknown |
| seeds | "three independent runs for each network architecture" (Tables `table:1`, `table:3_50k` captions) | stated |
| metric | test AUC per background and pooled, ε_B at ε_S = 0.3, 0.7 | stated |

## Published results

Test AUC at 48k training events, mean (uncertainty in the last digit) over three runs. Per background, Table
`table:1` (l.551-612):

| background | BDT | BDT_int | FCN | PN | PN_int | PN_int.SM | ParT | ParT_int | ParT_int.SM |
|---|---|---|---|---|---|---|---|---|---|
| ttbar+h | 0.825(0) | 0.831(0) | 0.821(2) | 0.824(0) | 0.842(1) | 0.846(1) | 0.824(0) | 0.837(2) | 0.846(1) |
| ttbar+W | 0.891(0) | 0.895(0) | 0.887(0) | 0.887(0) | 0.895(2) | 0.900(1) | 0.896(1) | 0.899(1) | 0.905(2) |
| ttbar+WW | 0.740(0) | 0.746(0) | 0.737(1) | 0.742(0) | 0.760(1) | 0.765(0) | 0.737(0) | 0.767(1) | 0.769(0) |
| ttbar+Z | 0.833(0) | 0.856(0) | 0.836(0) | 0.851(0) | 0.879(1) | 0.887(1) | 0.839(1) | 0.885(0) | 0.891(1) |

All backgrounds pooled (Table `table:3_50k`, l.616-640): PN 0.8257, PN_int 0.8436, PN_int.SM 0.8493; ParT 0.8236,
ParT_int 0.8469, ParT_int.SM 0.8527.

Reading: on the same inputs, the plain PN and ParT are 0 to +0.015 AUC above the FCN; adding m_ij and ΔR_ij
adds +0.003 to +0.046 (ParT) on each background. Not copied to `benchmarks/`: a different task.

## Ambiguities and reproduction notes

1. "int." always adds both m_ij and ΔR_ij; the paper reports no PN or ParT variant with only one of them, and no
   variant that learns pair functions from raw four-vectors without computed invariants.
2. The FCN sees 12 pT-ordered objects with four-momentum components only; the transformer sees all objects with type
   tags plus MET at its head. The FCN and the plain ParT therefore differ in inputs as well as architecture.
3. The 240k-event tables are referred to the appendix (l.648, tables `table:4`, `table:4top_240k`) but are not in
   the indexed source; the learning curve is a figure only. Whether the plain ParT gains on the FCN with more data is
   not readable from the text. Unresolved.
4. Uncertainties "(0)" in the last digit for some entries mean a spread below the printed precision over three runs.

## Ideas to test

- **Transformer over the six HIGGS objects without pairwise physics inputs** (ParT "plain"): the evidence here is that
  it is level with an FCN on the same objects at 48k events (Table `table:1`). Expected effect on HIGGS at 10M rows:
  small, sign unknown. Cost: a 4-8 layer, 64-128-dim attention model over 7 tokens (6 objects plus a global token
  for the 7 high-level columns) is a few times our MLP's arithmetic per event; about 300 lines.
- **FLAG: pairwise invariant masses and ΔR in the attention bias or edges** (the "int." variants): this is where the
  gain is, +0.023 pooled AUC for ParT at 48k events. Each U_ij is computed from the two objects' four-vectors (pair
  mass, ΔR). In HIGGS the four-vectors can be rebuilt only up to per-column scale factors (pT scaled to mean 1 per
  column, η divided by its own SD), and 7 such masses already enter as columns 21-27. A user decision under TASK.md;
  the plain variants without them are reported (columns PN and ParT above).

## Citation

```bibtex
@article{Builtjes2022Attention,
  title = {Attention to the strengths of physical interactions: Transformer and graph-based event classification for particle physics experiments},
  author = {Luc Builtjes and Sascha Caron and Polina Moskvitina and Clara Nellist and Roberto Ruiz de Austri and Rob Verheyen and Zhongyi Zhang},
  year = {2022},
  eprint = {2211.05143},
  archivePrefix = {arXiv},
  primaryClass = {hep-ph},
  journal = {SciPost Phys. 19, 028 (2025)},
  doi = {10.21468/SciPostPhys.19.1.028}
}
```

BibTeX built from the arXiv record (it names the journal, SciPost Phys. 19, 028 (2025)); the INSPIRE-HEP entry
(Builtjes:2022usj) carries the journal year 2025, three years after the arXiv year, which `labmind lit verify` rejects.
The DOI is not in Semantic Scholar (HTTP 404 on 2026-12-17), so the default `labmind lit verify` fails on it;
`labmind lit verify arxiv:2211.05143 --doi-source inspire` resolves it to this paper and returns VERIFIED.
