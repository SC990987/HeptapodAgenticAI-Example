---
type: paper
id: arxiv:2304.00902
title: 'FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction'
authors: [Kelong Mao, Jieming Zhu, Liangcai Su, Guohao Cai, Yuru Li, Zhenhua Dong]
year: 2023
venue: AAAI 2023
doi: null
url: https://arxiv.org/abs/2304.00902v4
code: null
datasets: [Criteo (45.8M rows), Avazu (40.4M), MovieLens (2.0M), Frappe (0.29M)]
tags: [ctr, recommender, two-stream-mlp, feature-interaction, bilinear-fusion, auc,
  tuned-baselines]
relevance: medium
status: read
ingested: '2026-12-19'
version: v4
categories: [cs.IR]
source_sha256: 9ad420bc76395aa406c44f9ed3c30e60af0cbf431addf11eb9e3fb9deedd364d
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Click-through rate (CTR) prediction is one of the fundamental tasks for online advertising and recommendation. While multi-layer perceptron (MLP) serves as a core component in many deep CTR prediction models, it has been widely recognized that applying a vanilla MLP network alone is inefficient in learning multiplicative feature interactions. As such, many two-stream interaction models (e.g., DeepFM and DCN) have been proposed by integrating an MLP network with another dedicated network for enhanced CTR prediction. As the MLP stream learns feature interactions implicitly, existing research focuses mainly on enhancing explicit feature interactions in the complementary stream. In contrast, our empirical study shows that a well-tuned two-stream MLP model that simply combines two MLPs can even achieve surprisingly good performance, which has never been reported before by existing work. Based on this observation, we further propose feature gating and interaction aggregation layers that can be easily plugged to make an enhanced two-stream MLP model, FinalMLP. In this way, it not only enables differentiated feature inputs but also effectively fuses stream-level interactions across two streams. Our evaluation results on four open benchmark datasets as well as an online A/B test in our industrial system show that FinalMLP achieves better performance than many sophisticated two-stream CTR models. Our source code will be available at MindSpore/models.

Summary: under one FuxiCTR protocol with about 30 grid-search runs per model, a tuned plain MLP beats every explicit
feature-interaction network used alone on Criteo (81.37% AUC against at most 81.34%), and two MLP streams in parallel
(DualMLP) match the sophisticated two-stream models (81.42). FinalMLP adds per-stream feature gating and a bilinear
fusion of the two streams' outputs and reads 81.49 ± 0.017 (Std 1.7e-4) on Criteo: +0.0012 over the single MLP and
+0.0007 over DualMLP. For HIGGS: the gain of "two MLP streams" over one MLP (+0.0005 on Criteo) is the size of a small
ensemble's gain, and the bilinear head is the only part that is not an ensemble in disguise.

## Claims
- **A tuned MLP alone beats explicit interaction networks** (Sec. MLP vs. Explicit Feature Interactions, l.570-574):
  "Surprisingly, we observe that MLP can perform neck to neck with or even outperform the well-designed explicit
  feature interaction networks. For example, MLP achieves the best performance on Criteo, MovieLens, and Frappe, while
  attaining the second-best performance on Avazu". *Shown* (Table `tab::single_model_comparison`).
- **Two plain MLP streams are as good as the sophisticated two-stream models** (Sec. DualMLP and FinalMLP vs.
  Two-Stream Baselines, l.580): "With careful tuning of MLP layers of the two streams, DualMLP can achieve comparable or
  even better performance compared to the other sophisticated two-stream baselines." Stream diversity helped: "increasing
  stream network diversity by setting different MLP sizes in two streams can improve the performance of DualMLP."
  *Shown* (Table `tab:two_stream_model_comparison`); the diversity statement has no table.
- **FinalMLP is best on all four datasets** (same section, l.582): "FinalMLP significantly surpasses the existing
  strongest two-stream models by 0.12 points (DCNv2), 0.23 points (xDeepFM), and 0.11 points (AutoInt+) in AUC on
  Avazu, MovieLens, and Frappe, respectively." *Shown*; the number of runs behind the Std row is not given.
- **Bilinear fusion matters more than gating** (Sec. Effects of Feature Selection and Bilinear Fusion, l.688): "the
  bilinear fusion plays a more important role than the feature selection since replacing the former causes more
  performance degradation." *Shown* in Fig. `fig:ablation_studies` (Avazu, MovieLens, Frappe; curves only).
- **0.001 AUC threshold** (Sec. Evaluation Metric, l.460): "a 0.1-point increase in AUC is recognized as a significant
  improvement in CTR prediction". *Stated*.

## Methods and algorithms
Two MLP streams on the same concatenated feature embeddings e; stream-specific gating h_i = 2 sigma(Gate_i(x_i)) ⊙ e
with conditioning inputs x_i that are learnable vectors or user/item features (Sec. Stream-Specific Feature Selection,
l.356-366); bilinear fusion of the stream outputs, split into k heads to save compute (Sec. Multi-Head Bilinear
Fusion).

## Mathematical formulations
Bilinear fusion (Eq. `equ:bilinear`, l.373-376):
$\hat{y} = \sigma(b + \mathbf{w}_1^{T}\mathbf{o}_1 + \mathbf{w}_2^{T}\mathbf{o}_2 + \mathbf{o}_1^{T}\mathbf{W}_3\mathbf{o}_2)$;
W_3 = 0 recovers concatenation with a linear head; o_1 = o_2 gives an FM-like second-order term (l.378-386).

## Architecture
Embedding dimension 10; default MLP [400, 400, 400]; the two streams tuned at 1-3 layers each (Sec. Implementation,
l.484). *Stated*.

## Training protocol and hyperparameters
- Data: preprocessed splits of the AFN paper (Sec. Datasets, l.430); Criteo 45,840,617 rows, 39 fields; Avazu
  40,428,967, 22 fields; MovieLens 2,006,859; Frappe 288,609 (Table `tab:dataset`). Split ratios: *unknown* from the
  sections read (AFN's settings).
- Batch 4096; lr 1e-3 or 5e-4; other hyper-parameters (embedding regularization, dropout) by grid search, about 30 runs
  per model (l.484). *Stated*. Optimizer: *unknown* from the text (FuxiCTR default, not checked).
- Seeds: a Std is reported per model, so several runs were made; their number is *unknown*.

## Published results
Test AUC %, Table `tab:two_stream_model_comparison` (l.488-512), mean and Std (number of runs not stated):
- Criteo: WideDeep 81.38; DeepFM 81.38; DCN 81.39; xDeepFM 81.39; AutoInt+ 81.39; AFN+ 81.43; DeepIM 81.40; MaskNet
  81.39 (Std 1.3e-4); DCNv2 81.42 (2.0e-4); EDCN 81.47; DualMLP 81.42 (5.6e-4); FinalMLP 81.49 (1.7e-4).
- Avazu: MaskNet 76.49; DCNv2 76.54; DualMLP 76.57; FinalMLP 76.66 (4.9e-4).
Single-stream models, Table `tab::single_model_comparison` (l.519-560), AUC %: Criteo MLP 81.37, CrossNetV2 81.27,
AutoInt 81.26, FiGNN 81.34, CIN 81.17, FM 80.22, LR 78.86; Avazu MLP 76.30, SAM 76.32.
Heads (Table `tab:ablation_study_group`, l.668-684): Criteo AUC 0.8141 / 0.8144 / 0.8148 at k = 5 / 10 / 50; k = 1 OOM.
Production (Table `tab:offline`, l.702-714): AUC 71.78 base, 72.22 EDCN, 72.93 FinalMLP (8 heads).
Not HIGGS: nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The number of runs behind each Std is not stated. The AUC row is in percent and the Std row appears to be in
   fractions of AUC (inferred: values of 4.9e-5 to 2.6e-3 next to AUCs that differ by 0.01-0.1 points). Read that way,
   FinalMLP's 1.7e-4 and DualMLP's 5.6e-4 make the +0.0007 Criteo margin about one DualMLP standard deviation.
2. The Criteo MLP of Table `tab::single_model_comparison` (81.37) and the DNN of the BARS benchmark (81.40, card
   arxiv:2009.05794) come from different splits and embedding sizes; they agree in that a tuned MLP sits within 0.001 of
   the best interaction models.
3. Gating conditioned on user or item features has no analogue in HIGGS (no user/item fields); with learnable
   conditioning vectors it reduces to a learned per-feature input scaling per stream.

## Ideas to test
- **Two-stream MLP with bilinear fusion on HIGGS: low expected gain, cheap.** The only non-ensemble part, the bilinear
  head o_1^T W_3 o_2, adds a multiplicative interaction between two MLP representations. On Criteo, FinalMLP is +0.0007
  above DualMLP and +0.0012 above one MLP (Tables `tab:two_stream_model_comparison`, `tab::single_model_comparison`),
  differences of the size of E031's two-seed ensemble gain (+0.0015). A fair HIGGS screen would compare it with the
  two-seed E035 ensemble at equal training compute (two streams of 5x512 cost about two MLPs), which makes a gain
  unlikely; the transformer with pair features (E041) covers multiplicative physics interactions more directly.

## Citation

```bibtex
@InProceedings{Mao2023FinalMLPAE,
 author = {Kelong Mao and Jieming Zhu and Liangcai Su and Guohao Cai and Yuru Li and Zhenhua Dong},
 booktitle = {AAAI Conference on Artificial Intelligence},
 pages = {4552-4560},
 title = {FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction},
 year = {2023}
}
```
