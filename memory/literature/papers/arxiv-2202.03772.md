---
type: paper
id: arxiv:2202.03772
title: Particle Transformer for Jet Tagging
authors: [Huilin Qu, Congqiao Li, Sitian Qian]
year: 2022
venue: Proceedings of the 39th International Conference on Machine Learning, PMLR
  162:18281-18292, 2022
doi: null
url: https://arxiv.org/abs/2202.03772v3
code: https://github.com/jet-universe/particle_transformer
datasets: ['JetClass (100M jets, 10 classes)', Top tagging (1.2M training jets), Quark-gluon]
tags: [hep, jet-tagging, transformer, pairwise-features, data-scaling, pretraining,
  not-higgs-uci]
relevance: medium
status: read
ingested: '2026-12-17'
version: v3
categories: [hep-ph, cs.LG, hep-ex, physics.data-an]
source_sha256: d14b700ef4083b9a2c34162dd94d30ef903736052f31c3159c0488c7d4be6cf1
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): Jet tagging is a critical yet challenging classification task in particle physics. While deep learning has transformed jet tagging and significantly improved performance, the lack of a large-scale public dataset impedes further enhancement. In this work, we present JetClass, a new comprehensive dataset for jet tagging. The JetClass dataset consists of 100 M jets, about two orders of magnitude larger than existing public datasets. A total of 10 types of jets are simulated, including several types unexplored for tagging so far. Based on the large dataset, we propose a new Transformer-based architecture for jet tagging, called Particle Transformer (ParT). By incorporating pairwise particle interactions in the attention mechanism, ParT achieves higher tagging performance than a plain Transformer and surpasses the previous state-of-the-art, ParticleNet, by a large margin. The pre-trained ParT models, once fine-tuned, also substantially enhance the performance on two widely adopted jet tagging benchmarks. The dataset, code and models are publicly available at https://github.com/jet-universe/particle_transformer.

Summary: the primary ParT paper. A NormFormer-style transformer over the particles of a jet whose attention logits get
an additive bias U from four pairwise features computed from the particles' four-vectors (ln ΔR, ln kT, ln z, ln m²).
On JetClass (100M training jets, up to about 100 particles each) ParT reaches accuracy 0.861 / AUC 0.9877 against
0.849 / 0.9859 for the same transformer without the pair bias ("ParT (plain)") and 0.844 / 0.9849 for ParticleNet
(Table `tab:jet-class`, l.320-343). The pair-bias gain is the paper's evidence that computed pair invariants help even
when the four-vectors are already inputs. Training-set scaling 2M → 10M → 100M is also reported (Table
`tab:perf-vs-size`). Jet tagging with many constituents, not event classification with six objects.

## Claims

- **Pair bias helps although it adds no information** (Sec. "Experiments on JetClass", l.392): "A drop of 1.2\% in
  accuracy is observed compared to the full ParT, and the background rejection is reduced by 20--30\% for most
  signals. Note that, replacing P-MHA with plain MHA implies that the particle interaction input is discarded
  completely, but this does not lead to any reduction of information content, as the interaction features ... are
  derived purely from the energy-momentum 4-vectors, which are already used as particle features". Shown on one
  training run per model (no spread given for JetClass).
- **More data helps ParT more than ParticleNet** (l.421): "For the ParticleNet model, a drop of 0.7\% in accuracy is
  observed when the training dataset size is reduced to 10\,M ... For the ParT model, the impact is even larger, the
  degradation in accuracy becomes 1.1\% and 2.5\% when the training dataset is reduced to 10\% and 2\%". Also "No
  overfitting is found in either case."
- **Cost** (l.423): ParT has more than 5x ParticleNet's parameters but 40% fewer FLOPs; "the FLOPs of ParT are 30\%
  higher than ParT (plain), which mostly comes from the encoding of the pairwise features, because the computational
  cost there scales quadratically with the number of particles".
- **Pre-training on a larger related dataset helps** (Table `tab:top-tagging`, l.455-481): ParT fine-tuned from
  JetClass reaches AUC 0.9877 on top tagging against 0.9858 from scratch.

## Methods and algorithms

- Interaction features (Eq. `interaction`, l.284-290): for particles a, b: Δ = sqrt((y_a − y_b)² + (φ_a − φ_b)²),
  kT = min(pT,a, pT,b) Δ, z = min(pT,a, pT,b)/(pT,a + pT,b), m² = (E_a + E_b)² − ‖p_a + p_b‖²; logarithms taken.
- P-MHA: SoftMax(QK^T/√d_k + U)V; U from a pointwise 1D convolution over the pair features; the same U in every
  particle attention block (Sec. "Model Architecture", l.292-298).
- Class attention: two blocks in which a class token attends to the particle embeddings (l.300-308).

## Architecture

"The baseline ParT model has a total of $L=8$ particle attention blocks and 2 class attention blocks. It uses a
particle embedding of a dimension $d=128$, encoded from the input particle features using a 3-layer MLP with (128,
512, 128) nodes" (l.310); pair features encoded by a 4-layer pointwise convolution with (64, 64, 64, 8) channels;
8 heads (inferred from 8 output channels). 2.14M parameters, 340M FLOPs per jet; ParT (plain) 2.13M and 260M
(Table `tab:cost`, l.425-446). "The choice of hyperparameters provides a reasonable baseline but is not extensively
optimized." (l.311)

## Training protocol and hyperparameters

| item | value | status |
|---|---|---|
| data | JetClass: 100M training jets, 10 classes; 17 per-particle features (Table `tab:inputs`, l.347) | stated |
| optimizer | Lookahead (k = 6, α = 0.5) over RAdam (β1 = 0.95, β2 = 0.999, ε = 1e-5), batch 512, lr 1e-3, no weight decay (l.345) | stated |
| length and schedule | 1M iterations (about 5 epochs); lr constant for 70%, then exponential decay to 1% every 20k iterations (l.345) | stated |
| selection | checkpoint with the best validation accuracy, evaluated every 20k iterations (l.345) | stated |
| data-size study | 2% (100k iterations) and 10% (1M iterations) of JetClass (l.421) | stated |
| top tagging | 1.2M / 0.4M / 0.4M jets; from scratch 20 epochs; fine-tuning 20 epochs, lr 1e-4 (pre-trained) and 5e-3 (new head), weight decay 0.01; 9 runs, median-accuracy model reported with the spread (l.452-454) | stated |
| seeds on JetClass | not stated | unknown; inferred one run per model |

## Published results

JetClass test set, Table `tab:jet-class` (l.320-343): accuracy / macro AUC: PFN 0.772 / 0.9714; P-CNN 0.809 / 0.9789;
ParticleNet 0.844 / 0.9849; ParT 0.861 / 0.9877; ParT (plain) 0.849 / 0.9859.

Training-set size, Table `tab:perf-vs-size` (l.396-419): ParT 2M 0.836 / 0.9834, 10M 0.850 / 0.9860, 100M 0.861 /
0.9877; ParticleNet 2M 0.828 / 0.9820, 10M 0.837 / 0.9837, 100M 0.844 / 0.9849.

Top tagging test set, Table `tab:top-tagging` (l.455-481), AUC (1/ε_B at ε_S = 0.3): PFN 0.9819 (888 ± 17);
ParticleNet 0.9858 (1615 ± 93); LorentzNet 0.9868 (2195 ± 173); ParT 0.9858 (1602 ± 81); ParT-f.t. 0.9877 (2766 ±
130). Values for other models are copied by the authors from the cited papers.

Not copied to `benchmarks/`: a different task.

## Ambiguities and reproduction notes

1. The ParT (plain) ablation keeps the 7 kinematic per-particle inputs (Δη, Δφ to the jet axis, log pT, log E, their
   jet fractions, ΔR to the axis), which are themselves computed quantities. "Plain" removes only the pair bias.
2. JetClass results are single trainings without a reported spread; the 0.0018 AUC gap between ParT and ParT (plain)
   cannot be checked against seed noise from this paper.
3. The data-size rows at 2M were trained for 100k iterations, the others for 1M; data size and training length are
   confounded at 2M (the authors state it had converged, l.421).

## Ideas to test

- **FLAG: ParT-style pair bias over the six HIGGS objects**, computing ln ΔR, ln kT, ln z, ln m² from each object
  pair's rebuilt four-vector. The ablation here (+0.012 accuracy, +0.0018 AUC on JetClass) is the strongest evidence
  that pair invariants help a transformer even when four-vectors are inputs. In HIGGS three obstacles: (1) TASK.md
  excludes new hand-engineered inputs, which these are; (2) the UCI columns give pT and η only up to per-column
  factors (pT scaled to mean 1 per column, η divided by its SD), so m² is wrong by object-pair factors unless the
  factors are recovered; (3) the 7 high-level columns already hold the physically chosen pair and triple masses.
  The variant without the bias (ParT plain) is reported, and it is still above ParticleNet on JetClass.
- **Plain transformer over HIGGS objects (no pair bias)**: on JetClass, ParT (plain) is +0.005 accuracy over
  ParticleNet at 100M jets; at event level with 6 objects the gain over a strong MLP is unknown (cards
  `arxiv:2211.05143`, `arxiv:2607.18022`). Cost on our machine: at d = 128, 8 blocks and 7 tokens, roughly 2-3M
  multiply-adds per event, 2-3 times our MLP (our estimate), with attention overhead on MPS; about 300 lines.
- **Data scaling**: ParT gains +0.011 accuracy from 10M to 100M jets with no overfitting, while our MLP memorizes late
  at 10M rows (I006). If a transformer over objects needs more data than an MLP, 10M rows may favour the MLP.

## Citation

```bibtex
@inproceedings{Qu2022ParticleTF,
  title = {Particle Transformer for Jet Tagging},
  author = {Huilin Qu and Congqiao Li and Sitian Qian},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {162},
  pages = {18281--18292},
  year = {2022},
  eprint = {2202.03772},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-19 (reference check of E045's report): Semantic Scholar returns an @Article with the
venue only in booktitle, which BibTeX ignores, and author names that differ from arXiv's; INSPIRE's entry (Qu:2022mxj)
has no venue. Authors and title from the arXiv record; venue, volume and pages from this card's venue field (Proceedings
of the 39th International Conference on Machine Learning, PMLR 162:18281-18292, 2022).
