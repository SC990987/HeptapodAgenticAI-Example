---
type: paper
id: arxiv:2607.18022
title: Benchmarking Machine Learning Architectures for ttH Multilepton Signal Sensitivity
authors: [Lukáš Viceník, André Sopczak, Oleksandr Shekhovtsov]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2607.18022v1
code: null
datasets: ['ttH multilepton vs ttW, ttZ (Delphes), 593,390 events']
tags:
- hep
- event-classification
- benchmark
- mlp
- xgboost
- mpnn
- particle-transformer
- lorentznet
- rope
- data-scaling
- five-seeds
- not-higgs-uci
- preprint
relevance: high
status: read
ingested: '2026-12-17'
version: v1
categories: [hep-ph]
source_sha256: 1ff192c26e23d1b5d3ed67e20d6ca70fb5a319734a173807101918286a967651
bibtex_source: inspire
---

## TL;DR

> Abstract (verbatim): Statistical testing for signal discovery and signal-strength estimation in high-energy physics increasingly relies on machine-learning models trained on simulated data. We present a synthetic dataset for $t\bar t H$ multilepton signal--background classification and perform a systematic evaluation of machine-learning models ranging from the widely used XGBoost for tabular data to LorentzNet, which processes events with built-in Lorentz symmetry. Existing studies often differ in feature definitions, training procedures, and evaluation metrics, making it difficult to isolate the impact of model architecture on performance. To address this, we apply standardized training and hyperparameter-optimization procedures, construct a controlled hierarchy of feature sets, and perform a comprehensive comparison of the models. In addition to the analysis-driven metric of signal-strength uncertainty, we report the commonly used ROC AUC metric and show that under realistically weighted training, it correlates well with the uncertainty-based ranking of models. We further investigate model performance as a function of input feature set, training-set size, and the choice between channel-specific and unified multi-channel training. Our results establish the superiority of Particle Transformer and LorentzNet within the considered setup. We also identify potential avenues for further improvement, including more expressive architectures, joint training across additional analysis channels, and larger simulated datasets. Although this study focuses on a specific Higgs-boson analysis, we expect the main conclusions to generalize to a broader class of searches and measurements at the LHC and HL-LHC.

Summary: the most controlled event-level architecture comparison found: six models (MLP, XGBoost, a plain message-passing
network MPNN, MPNN with rotary azimuthal encoding, ParT with a pairwise physics bias, LorentzNet), the same raw
information at four feature levels, Optuna tuning on validation AUC, five seeds with independent splits, about 475k
training events with up to 14 objects. At full data and features the test AUC is MLP 0.7632, XGBoost 0.7710, MPNN
0.7794, MPNN+RoPE 0.7859, ParT 0.7986, LorentzNet 0.7987 (Table `tab:scaling`(a), l.1715-1735). The gap from the MLP to
the symmetric models does not shrink between 10% and 100% of the data. Caveat for HIGGS: here the MLP loses to XGBoost,
the reverse of HIGGS, on padded variable-multiplicity events; the structured models' margin partly reflects that.

## Claims

- **Ranking** (abstract): "Our results establish the superiority of Particle Transformer and LorentzNet within the
  considered setup." Shown in Tables `tab:features` (l.1671) and `tab:scaling` (l.1715), five seeds each.
- **XGBoost beats the MLP at every data fraction** (Sec. "Data-scaling study", l.1240): "For all training data
  fractions, XGBoost visibly outperforms MLP".
- **Plain message passing scales better than trees** (l.1245-1247): "At 100\%, MPNN significantly outperforms both flat
  models and shows no sign of saturation, suggesting further gains are achievable with larger datasets."
- **Exact azimuthal invariance helps at low data** (l.1255): "MPNN+RoPE surpasses XGBoost already at 10\% of the
  training data ... demonstrating that symmetry constraints alone are sufficient to overcome XGBoost's strength in the
  low-data regime."
- **ParT catches up with LorentzNet with data** (l.1258-1262): "at 100\%, its ROC AUC matches LorentzNet's ...
  ParT's slower start but steeper scaling allows it to catch up with sufficient training data".
- **Unconstrained models are not rotation invariant** (App. "Azimuthal rotation test", l.1879-1885): "Both MPNN+RoPE
  and ParT achieve exactly zero AUC variation across all rotation angles ... Unconstrained models show consistent
  non-zero sensitivity, with MPNN most affected, followed by XGBoost and MLP."

## Methods and algorithms

Six models (Table `tab:arch_props`, l.1512): MLP and XGBoost on a flat vector of 14 padded object slots; MPNN
(permutation invariant, no symmetry beyond); MPNN+RoPE (rotary position encoding of each object's φ, which makes
attention depend on Δφ only: exact SO(2) invariance); ParT (attention logit q_i·k_j/√d_h + PairEmbed(e_ij), Eq.
`part_attn`, l.649-653); LorentzNet (Lorentz group equivariant blocks whose messages are functions of Minkowski norms
and inner products ψ(‖x_i − x_j‖²_M), ψ(⟨x_i, x_j⟩_M), Eq. `lgeb_msg`, l.680-694).

Pairwise and invariant quantities computed inside the models (Sec. "Feature Set Hierarchy", l.902-958):
- ParT, core level: e_ij = [ΔR_ij, log kT_ij, log z_ij, log|m²_ij|] (Eq. `edge_core`, l.913-915); object level adds
  q_i q_j; detector level adds Δη_ij, Δφ_ij (Eq. `edge_det`, l.946-948). px, py and φ are stripped from node inputs.
- LorentzNet: node scalar ψ(m²) (plus charge or b-tag); four-momenta as equivariant coordinates (l.917-923).
- MPNN+RoPE: computes φ from (px, py) for the rotary encoding and drops px, py from node inputs (l.907-911).
- MLP, XGBoost, plain MPNN: no computed pair quantities.

## Architecture

Search spaces (Table `tab:search_spaces`, l.1548): MLP 1-6 layers of 64-1024 units, dropout 0-0.5, lr 1e-5 to 3e-3,
warmup and cosine; all neural models tune weight decay in [1e-6, 1e-3] and batch size 512-4096 (1024-4096 for
ParT); ParT 3-8 layers, hidden 128-512, pair embedding [64, 64, 64] fixed; LorentzNet 2-8 layers, hidden 64-256.
Final sizes per model: not read.

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| task | ttH (multilepton channels) vs ttW and ttZ, √s = 14 TeV, Delphes; six channels trained jointly (Table `tab:dataset`, l.229; Table `tab:selection`, l.1427) | stated |
| rows | 593,390 selected events (Table `tab:dataset`); 80/10/10 train/validation/test stratified by (channel, process) (l.962-964) | stated; about 475k training events (inferred) |
| objects | up to 4 leptons, 2 τ candidates, 8 jets, N ≤ 14 (Sec. "Event content", l.396-399); variable multiplicity, absent slots recorded | stated |
| feature levels | core: (E, px, py, pz); object: + charge or b-tag; detector: + (pT, η, φ, m); full: + 6 global event features (l.902-960; Table `tab:feature_dims`, l.1462) | stated |
| loss | cross-section-weighted BCE (Eq. `loss`, l.1019-1027) | stated |
| selection | Optuna TPE on validation ROC AUC; early stopping on validation; test used once (l.964-972) | stated |
| seeds | "Each final model configuration is trained five times with independent dataset splits" (l.978-979); mean and SD reported | stated |
| scaling study | fractions 10-100% at the full level (LorentzNet at object level); hyperparameters from the 10% HPO for 10-20%, from the 100% HPO for 40-100% (l.1208-1216) | stated |

## Published results

Test ROC AUC, mean over five seeds (SDs are in figures only). Data fraction at the full feature level (LorentzNet at the
object level), Table `tab:scaling`(a), l.1715-1735:

| model | 10% | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|---|
| MLP | 0.7411 | 0.7486 | 0.7527 | 0.7576 | 0.7611 | 0.7632 |
| XGBoost | 0.7564 | 0.7620 | 0.7653 | 0.7677 | 0.7698 | 0.7710 |
| MPNN | 0.7542 | 0.7594 | 0.7670 | 0.7705 | 0.7753 | 0.7794 |
| MPNN+RoPE | 0.7612 | 0.7683 | 0.7728 | 0.7780 | 0.7821 | 0.7859 |
| ParT | 0.7601 | 0.7685 | 0.7834 | 0.7903 | 0.7947 | 0.7986 |
| LorentzNet | 0.7786 | 0.7865 | 0.7914 | 0.7950 | 0.7969 | 0.7987 |

Feature level at 100% data, Table `tab:features`(a), l.1671-1690 (core / object / detector / full): MLP 0.7497 /
0.7527 / 0.7575 / 0.7627; XGBoost 0.7582 / 0.7628 / 0.7694 / 0.7712; MPNN 0.7677 / 0.7717 / 0.7769 / 0.7784;
MPNN+RoPE 0.7711 / 0.7743 / 0.7829 / 0.7857; ParT 0.7663 / 0.7788 / 0.7865 / 0.7982; LorentzNet 0.7890 / 0.7991 / - / -.

Differences read from these tables (our arithmetic): at 100% data, MPNN − MLP +0.0162, MPNN+RoPE − MPNN +0.0065,
ParT − MLP +0.0354; at 10% → 100% the LorentzNet − MLP gap goes from +0.0375 to +0.0355. Not copied to
`benchmarks/`: a different task.

## Ambiguities and reproduction notes

1. The flat MLP loses to XGBoost here (l.1240), whereas on full HIGGS tuned MLPs beat tuned GBDTs by about two points
   of error (card `arxiv:1909.06312`, Published results). The MLP's weight decay search stops at 1e-3 (Table
   `tab:search_spaces`), far below the 2e-2 that this project needed (E014), and its input is 14 padded slots of
   variable multiplicity. The margin of the structured models over the MLP may therefore be larger here than it would
   be against a strong MLP on a fixed six-object event. Unresolved.
2. Seed SDs appear only as bands in figures; the tables give means only, so the significance of the 0.0065 RoPE gain
   cannot be checked from the text.
3. LorentzNet runs only at the core and object levels because detector-level inputs are not Lorentz invariant; its
   best number (0.7991) uses less input information than ParT's (0.7982 at full). The comparison is therefore at
   unequal inputs by design.
4. Global event features at the full level are added to each token's embedding for ParT (l.676-677) and appended to
   the flat vector for the MLP; how MPNN uses them is not read.

## Ideas to test

- **Plain permutation-invariant MPNN or transformer over the six HIGGS objects, no computed pair quantities**: the
  cleanest evidence that structure alone helps at event level (+0.0162 AUC over a tuned MLP at 475k events, five
  seeds). Expected on HIGGS: smaller, because HIGGS events have a fixed six-object layout without padding and our MLP is
  strong; unknown sign at 10M rows. Cost: a 4-6 layer, 128-256-wide message passing over 6 nodes (30 directed edges)
  is about 2-5 times our MLP's arithmetic per event (our estimate); about 250 lines.
- **Exact azimuthal invariance by relative angles (RoPE on φ)**: +0.0065 AUC over MPNN at full data. In HIGGS the
  same can be had by rotating every event so that one object's φ is zero (canonicalization) or by RoPE in attention.
  FLAG: both compute Δφ between objects from the inputs; a user decision. The project already measured symmetry copies
  (E017, E021): +0.00564 val AUC alone, nothing on top of weight decay 2e-2.
- **FLAG: ParT pair bias (ΔR, log kT, log z, log m², Δη, Δφ) and LorentzNet (Minkowski products, ψ(m²))**: the
  largest gains here (+0.035 AUC over the MLP), computed inside the models from four-momenta that UCI HIGGS gives
  only up to per-column scale factors. Variants without them: the plain MPNN row (no pair features) is reported; a ParT
  without pair bias is not.

## Citation

```bibtex
@article{Vicenik:2026biy,
    author = "Viceník, Lukáš and Sopczak, André and Shekhovtsov, Oleksandr",
    title = "{Benchmarking Machine Learning Architectures for ttH Multilepton Signal Sensitivity}",
    eprint = "2607.18022",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "7",
    year = "2026"
}
```

INSPIRE-HEP BibTeX; author accents written in Unicode on 2026-12-17 (the INSPIRE record writes them as LaTeX `{\'\i}`, which `labmind lit verify` reads as a different surname).
