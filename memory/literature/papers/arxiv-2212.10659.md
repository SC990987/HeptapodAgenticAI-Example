---
type: paper
id: arxiv:2212.10659
title: Comparing Point Cloud Strategies for Collider Event Classification
authors: [Peter Onyisi, Delon Shen, Jesse Thaler]
year: 2022
venue: Phys. Rev. D 108, 012001 (2023)
doi: 10.1103/PhysRevD.108.012001
url: https://arxiv.org/abs/2212.10659v2
code: null
datasets: ['ttH(tau tau) vs ttbar, MadGraph+Pythia+Delphes ATLAS card, 160k events']
tags: [hep, event-classification, deep-sets, edgeconv, pairwise, point-cloud, small-data,
  not-higgs-uci]
relevance: high
status: read
ingested: '2026-12-17'
version: v2
categories: [hep-ph, hep-ex, physics.data-an]
source_sha256: 643c9a1e297c146c725e172ac6e441478586d3a8440c6fe735907a8238337444
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): In this paper, we compare several event classification architectures defined on the point cloud representation of collider events. These approaches, which are based on the frameworks of deep sets and edge convolutions, circumvent many of the difficulties associated with traditional feature engineering. To benchmark our architectures against more traditional event classification strategies, we perform a case study involving Higgs boson decays to tau leptons. We find a 2.5 times increase in performance compared to a baseline ATLAS analysis with engineered features. Our point cloud architectures can be viewed as simplified versions of graph neural networks, where each particle in the event corresponds to a graph node. In our case study, we find the best balance of performance and computational cost for simple pairwise architectures, which are based on learned edge features.

Summary: event-level (not jet-level) comparison of set architectures on ttH(ττ) vs ttbar with up to 15 jets per event,
112k training events, about 100k parameters per model. A "Pairwise" Deep Set over all ordered object pairs (a learned
edge function, average-pooled) reaches AUC 0.9568, against 0.9198 for an MLP on 8 engineered features and 0.9015 for an
MLP on the same per-object inputs flattened and pT-sorted (Table `tab:perf`, l.988-1004). Closest published analogue to
"replace our MLP on 28 columns by a pairwise set model over the 6 HIGGS objects", but at 1% of our training rows with
a weak flattened-input MLP baseline.

## Claims

- **Pairwise and tripletwise models are best** (Sec. "Performance of Point Cloud Architectures", l.1047): "The best
  performing architectures are based on tripletwise or pairwise information." Shown in Table `tab:perf` (one model
  per row; spread only in Table `tab:lat`).
- **Flattened-input MLP is much worse** (l.1051): "The dNN acting on the flattened point cloud has significantly worse
  performance, which indicates the importance of linking the point cloud data inputs to a suitable architecture for
  processing." The authors' reading (l.1064): "the poor performance of the dNN on the flattened point cloud implies to
  us that the increase in performance in our architectures comes from their improved methods of processing
  information from a collider event and not from simply increasing the amount of information given to an
  architecture." Speculative for other data sizes: one dataset of 112k training events.
- **Simple pairwise is enough** (l.1069-1071): "the Pairwise architecture, is comparable to the performance of
  architectures with (iterated) non-linear structures."
- **Recommendation** (Sec. "Computational Cost", l.1133): "we recommend the use of the Pairwise architecture for event
  classification."
- **Even a 1-dimensional pair latent beats the engineered-feature baseline** (Table `tab:lat` caption, l.1150): "Even
  for a latent dimension size of $2^0 = 1$, the Pairwise architecture outperforms the baseline ATLAS method."
- **Log of dimensionful inputs helps** (Sec. "Data Processing", l.930): "We found that taking the logarithm of the
  dimensionful features improved the training across architectures."

## Methods and algorithms

- Particlewise (Deep Sets, Eq. `particlewise_arch`, l.505-512): f(X) = F((1/M) Σ_i Φ(x_i)).
- Pairwise (Eq. `pairwise_arch`, l.522-531): f(X) = F((1/M²) Σ_i Σ_j Φ2(x_i, x_j)) over ordered pairs; Φ2 is an MLP on
  the concatenated pair; the authors note it equals an EdgeConv on the fully connected graph followed by average
  pooling.
- Tripletwise (Eq. `triplesum`): the same over ordered triplets (M³ terms).
- Nonlinear / iterated pairwise (Eqs. `edgeconvnl`, `iteratedecnl`) and nested concatenation of global features
  (Eqs. `nested`, `gen_nested`).

## Architecture

Model sizes (App. "Model Parameters", l.1506-1551), all with leaky ReLU and a 2-way softmax output:
- Pairwise: Φ2 with 5 layers of widths (64, 128, 256, 128, 64); F with 5 layers of 64; 104k parameters.
- Particlewise: Φ (128, 128, 128, 64), F 4 x 128; 100k.
- Nonlinear pairwise: Φ (64, 128, 256, 128, 64), Π 3 x 32, F 5 x 32; 96k.
- dNN baselines: "a batch normalization layer ... followed by 3 layers each 256 nodes wide" (l.1550); 134k (8 ATLAS
  features), 160k (flattened point cloud).

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| task | ttH with H→ττ vs ttbar, two τ-tagged jets plus ≥5 jets (≥2 b-tags) or ≥6 jets (≥1 b-tag), at most 15 jets (Sec. "Data Generation", l.840-866) | stated |
| simulation | MadGraph 5 v3.1.1, Pythia 8.245, Delphes 3.5.0 ATLAS card, anti-kT R = 0.4 (l.869-876) | stated |
| rows | 80k events per class (l.879); 70% train / 30% test (l.881); 30% of the training part held out for validation and early stopping (l.1095, l.1561) | stated; about 78k events actually fitted (inferred: 0.7 x 0.7 x 160k) |
| inputs per object | log(E_i/Ẽ_tot), log(M_i/M_tot), η_i, φ_i, log(pT_i/pT_tot), b-tag, τ-tag, where Ẽ_tot comes from the summed four-momentum (Eq. `rep`, l.906-918) | stated |
| missing transverse energy | an input of the ATLAS-feature models (l.899); not listed among the point-cloud inputs | inferred absent from the point clouds |
| flattened input | "a $p_T$-sorted and flattened version of the event representation ... with padding to make each event have 15 objects" (l.953) | stated |
| optimizer | Adam with AMSGrad, categorical cross-entropy (l.1559) | stated; lr and batch size unknown |
| stopping | stop when validation loss has not improved for 32 epochs, restore the best weights (l.1563); 38-149 epochs (Table `tab:time`) | stated |
| seeds | Table `tab:perf`: one model per row (no spread given); Table `tab:lat`: "mean and variance from 8 random initializations" (l.1147) | inferred single run for `tab:perf` |
| compute | two Tesla K80; Pairwise 25 s/epoch, dNN on flattened cloud 5 s, dNN on ATLAS features 10 s (Table `tab:time`, l.1098-1117) | stated |
| BDT | XGBoost tuned with Hyperopt, 297 trees, depth 10 (l.1566-1580) | stated |

## Published results

Test AUC (30% of 160k events), Table `tab:perf` (l.988-1004), one run per model:

| model | AUC | parameters | 1/ε_b at ε_s = 0.7 |
|---|---|---|---|
| Nonlinear Pairwise | 0.9590 | 96k | 37.4 |
| Iterated Nonlinear Pairwise | 0.9590 | 100k | 35.9 |
| Tripletwise | 0.9578 | 105k | 32.3 |
| Pairwise | 0.9568 | 104k | 31.7 |
| Nested Concatenation | 0.9277 | 105k | 14.6 |
| Particlewise (Deep Sets) | 0.9253 | 100k | 14.4 |
| BDT + ATLAS features + M_ττ(coll) | 0.9206 | - | 13.4 |
| dNN + ATLAS features | 0.9198 | 134k | 13.2 |
| dNN + flattened point cloud | 0.9015 | 160k | 9.8 |

Pairwise latent-dimension scan, mean ± spread over 8 initializations (Table `tab:lat`, l.1160-1167): latent 1:
0.9428 ± 0.0025; 16: 0.9550 ± 0.0010; 64: 0.9581 ± 0.0006; 128: 0.9584 ± 0.0010 (92k-117k parameters).

Not copied to `benchmarks/`: a different task (not this project's dataset).

## Ambiguities and reproduction notes

1. The flattened-input MLP is a weak baseline: 3 x 256 with early stopping on about 78k events, and its inputs are
   the same per-object features that the set models use. Whether a large, regularized MLP closes the gap at 10M rows is
   not tested in the paper. Unresolved.
2. "Mean and variance" in Table `tab:lat` (l.1147) does not say whether ± is a standard deviation or a variance; read
   as a spread over 8 runs. The main table has no spread, so differences below about 0.002 AUC between its rows are
   within the seed spread of Table `tab:lat`.
3. Learning rate, batch size and the number of training epochs per model before stopping are given only as epoch
   counts (Table `tab:time`). Code: none linked in the source.

## Ideas to test

- **Pairwise set model over the six HIGGS objects** (lepton, MET, four jets; 30 ordered pairs of distinct objects),
  Φ2 an MLP on the concatenated pair of raw per-object columns plus a learned object-type embedding, mean-pooled,
  then F an MLP that also takes the 7 high-level columns (the paper's "nested concatenation of global features" is
  the analogue). Expected effect at 10M rows: unknown; the paper's +0.055 AUC over a flattened-input MLP was measured at
  about 78k fitted events against a 160k-parameter MLP, and our 5x512 MLP already reaches val AUC 0.89878 (E028).
  Cost: Φ2 at the paper's widths is about 83k multiply-adds per pair, 30 pairs per event, about 2.4 times our
  5x512 MLP's 1.06M per event (our arithmetic), plus the memory traffic of 30 pair activations; perhaps 2-4 min per
  10M-row epoch on the M5 (not measured). Code: about 150 lines (a pair-expansion module and a config switch).
- **FLAG (physics quantities)**: the paper's per-object inputs are computed physics quantities (energy, object mass,
  pT and energy fractions of the event total, l.906-918); TASK.md excludes new hand-engineered inputs, so a HIGGS
  version must feed the raw scaled columns. No variant without these inputs is reported. The pair function itself is
  learned; it does not compute ΔR or masses.

## Citation

```bibtex
@article{Onyisi:2022hdh,
    author = "Onyisi, Peter and Shen, Delon and Thaler, Jesse",
    title = "{Comparing point cloud strategies for collider event classification}",
    eprint = "2212.10659",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    reportNumber = "MIT-CTP 5473",
    doi = "10.1103/PhysRevD.108.012001",
    journal = "Phys. Rev. D",
    volume = "108",
    number = "1",
    pages = "012001",
    year = "2023"
}
```
