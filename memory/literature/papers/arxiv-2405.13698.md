---
type: paper
id: arxiv:2405.13698
title: How to set AdamW's weight decay as you scale model and dataset size
authors: [Xi Wang, Laurence Aitchison]
year: 2025
venue: ICML 2025
doi: null
url: https://arxiv.org/abs/2405.13698v3
code: null
datasets: [ImageNet 32x32 subsets, CIFAR-10, OpenWebText]
tags: [adamw, weight-decay, ema-timescale, hyperparameter-transfer, overfitting]
relevance: high
status: read
ingested: '2026-12-14'
version: v3
categories: [cs.LG, cs.AI]
source_sha256: 7658a0b1c4f8b5a33ee03dff8f7f6b514a252e7879c65ccaf4eaf4968e22243a
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): The scaling of the optimal AdamW weight decay hyperparameter with model and dataset size is critical as we seek to build larger models, but is poorly understood. We show that weights learned by AdamW can be understood as an exponential moving average (EMA) of recent updates. This gives critical insights for how to set the weight decay in AdamW, and how the weight decay should scale with model and dataset size. In particular, the key hyperparameter for an exponential moving average is the EMA timescale. Intuitively, the EMA timescale can be understood as the number of recent iterations the EMA averages over. We find that the optimal timescale, measured in epochs, is roughly constant as we change model and dataset size. Moreover, given a learning rate, there is a one-to-one mapping from the EMA timescale to the weight decay hyperparameter. Thus, if the optimal EMA timescale is constant, that implies that as the dataset size increases, the optimal weight decay should fall and as the model size increases, the optimal weight decay should increase (if we follow the muP recommendation for scaling the learning rate). We validate these scaling rules on ResNet-18 and Vision Transformers trained on CIFAR-10 and ImageNet, and on NanoGPT pre-training on OpenWebText. Finally, we found that as training progresses, muP's learning rate scaling breaks down for AdamW unless weight decay is scaled appropriately.

Summary: with torch's AdamW (decay lr x wd per step), the weights are an EMA of recent updates with timescale
1/(lr x wd) steps, or tau_epoch = 1/(lr x wd x N/B) epochs. The optimal tau_epoch is roughly constant across dataset
and model sizes and, for multi-epoch training, lies between one epoch and the total number of epochs. For I002 this
turns "weight decay 1e-4" into a number: at lr 4e-3, batch 1024 and 10M rows, tau_epoch = 256 epochs, six times
the 40-epoch run, so the weights never forget their early updates and the decay barely acts (Ideas to test).

## Claims
- **AdamW as an EMA** (Sec. "AdamW as an EMA", Eq. `eq:adamw`, source l.390): "w_{t} = (1- \eta_t \lambda) w_{t-1} -
  \eta_t \frac{\mh_t}{\sqrt{\vh_t} + \epsilon}", in "the parameterization used by major optimization libraries such as
  torch.optim [...] where the decay for w_{t-1} is controlled by the product \eta_t \lambda" (same section). With
  1/tau_iter = eta_t lambda, "the EMA averages over roughly the last \tauiter minibatch updates" (l.429). *Derived*
  (an approximation: the updates are correlated with the weights, same section).
- **Timescale in epochs** (Sec. "Transferring weight decay across dataset sizes", Eq. `eq:tauepoch`, l.668):
  "\tauepoch = \tauiter / M = 1/\b{\eta \lambda N / B}", with N training samples and B the batch size. *Definition*.
- **The optimal tau_epoch transfers** (Introduction, l.294): "We empirically observed that the optimal \tauepoch is
  \emph{stable} across model and dataset sizes". Shown on ResNet-18 and ViT on ImageNet 32x32 subsets (Fig.
  `fig:vary_dataset_size`) and NanoGPT on OpenWebText subsets (Fig. `fig:nanogpt_dataset_size`). *Shown* in figures;
  the optimal values are not given as numbers.
- **Where the optimum lies for multi-epoch training** (Related work, "Work after us", l.984): "our manuscript only
  considered high epoch training where the same dataset is repeated multiple times, and suggests that optimal
  \tauepoch should stay constant and lies between one and the total number of epochs as dataset sizes increase."
  *Stated* as a summary of their experiments.
- **Scale-invariant networks** (Sec. "Formalizing intuition from the EMA", Theorem `thm`, l.455-484): for a network
  whose output is unchanged when the weights are rescaled, "only two parameters are relevant to the trajectory: the
  EMA timescale (and its schedule), \tauitert, and the scale of the initial learning rate relative to the weight
  init." (l.484). *Proved* for scale-invariant networks only.

## Methods and algorithms
Analysis of torch-style AdamW as an EMA; sweeps of lambda at fixed learning rate over dataset subsets and model widths,
plotted against lambda and against tau_epoch.

## Mathematical formulations
- Eq. `eq:adamw` (l.390): w_t = (1 - eta_t lambda) w_{t-1} - eta_t m_t / (sqrt(v_t) + eps).
- tau_iter = 1/(eta lambda) (Sec. "AdamW as an EMA"); Eq. `eq:tauepoch` (l.668): tau_epoch = tau_iter / M =
  1/(eta lambda N / B); Eq. `eq:lambda:dataset_size`: lambda = 1/(eta M tau_epoch).

## Architecture
ResNet-18 (kuangliu pytorch-cifar), ViT (omihub777 ViT-CIFAR, with QK layernorm), NanoGPT 124M (Appendix "Model
specification", l.1789-1808). All have normalization layers (weights "followed by normalization such as
batchnorm or layernorm", l.1475); none is a plain unnormalized MLP.

## Training protocol and hyperparameters
- Optimizer: torch AdamW; no weight decay on normalization layers (Sec. "Scaling weight decay...", l.544). *Stated*.
- ImageNet 32x32 dataset-size sweep: subsets of 80, 160, 320 and 640 images per class and the full 1.28M; batch 100;
  initial lr 1e-3; cosine decay to 0.1 of the initial lr; metrics after 100 epochs (l.688, l.693). *Stated*.
- Lambda grid: l.688 says "swept \lambda from 10^{-3} to 10^3"; Appendix "Hyperparameter range" (l.1816) says
  "\lambda = (2.5 \times 10^{-6}) \times 2^i with i\in \{0, 1, \dotsc, 15\}". *Stated, inconsistent* (Ambiguities 1).
- NanoGPT: 124M parameters, about 4 epochs on 1/4, 1/2 and all of OpenWebText, batch 122,880 tokens, cosine lr 6e-4
  to 6e-5, lambda 2^-8 to 2 (Sec. "Transferring weight decay across dataset sizes"). *Stated*.
- Seeds: "three distinct random seeds" for image classification, one for LLM pre-training (l.547). *Stated*.
- Regularization besides weight decay: CIFAR-10 ViT runs used auto-augment and label smoothing 0.1, "crucial for
  reaching the level of test accuracy reported by the repo" (l.1794); ImageNet runs used label smoothing with
  random crops and flips (same section). *Stated*.

## Published results
All results are in figures (no tables in the source): performance against lambda and against tau_epoch per dataset
size and model width. The location of the optimum is marked in the figures, not given as a number. No tabular data,
no HIGGS: nothing comparable with this project's metrics; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. The lambda range of the ImageNet sweep is given twice and differently (l.688: 1e-3 to 1e3; l.1816: 2.5e-6 x 2^i,
   i = 0-15, i.e. 2.5e-6 to about 0.08). Unresolved; it does not affect the tau_epoch definition used here.
2. The optimal tau_epoch is shown only graphically; "between one and the total number of epochs" (l.984) is the only
   numerical statement. Used here as a range, not as a point estimate.
3. tau_epoch is defined with the initial (peak) learning rate (Fig. `fig:vary_dataset_size` caption: "the
   corresponding timescale \tauepoch computed with the initial learning rate"). Under a cosine schedule the
   time-averaged lr is about half the peak, so the effective timescale is about twice the peak-lr value.
4. The exact trajectory result (Theorem `thm`) needs a scale-invariant network. This project's plain MLP
   (`configs/modern/`, `model.norm: none`) is not scale-invariant: there, weight decay also shrinks the output scale
   directly, so it acts as a true L2 penalty on the function as well as on the effective step size.

## Ideas to test
- **I002: weight decay sized by its timescale (2026-12-14).** For the q006 recipe, tau_epoch = 1/(lr x wd x N/B)
  with N = 10,000,000 and B = 1024 (N/B = 9,765.6 steps per epoch): at wd 1e-4, 1,024 epochs at lr 1e-3, 512 at
  2e-3 and 256 at 4e-3 (peak lr; about twice that averaged over the cosine, Ambiguities 3), against runs of 40
  epochs. The paper's optimum for multi-epoch training lies between one epoch and the total number of epochs (l.984);
  at lr 4e-3 that range is wd = 1/(lr x 9,765.6 x tau_epoch) = 6.4e-4 (tau_epoch 40) to 2.6e-2 (tau_epoch 1), that
  is 6 to 256 times the current 1e-4. This agrees with the issue's measurement that the decay shrinks the weights by
  only 2-11% per run (I002, Diagnosis 1). Arms at lr 4e-3: wd 1e-3 (tau_epoch 25.6) and 1e-2 (tau_epoch 2.6);
  config only (`optim.weight_decay`), 0.3 h per 40-epoch 5x512 seed. Expected effect: lower final-weights val BCE and
  a smaller fixed-weight gap, since the weights forget the updates that fit individual rows; on an unnormalized MLP
  the larger decay also bounds the logit scale (Ambiguities 4), so the recalibrated BCE and the AUC must be read
  alongside, as the issue requires. Risk: too large a decay underfits; the arm with tau_epoch near 1 tests that edge.
  When the learning rate changes, keep tau_epoch fixed rather than wd (Eq. `eq:lambda:dataset_size`).
- **I003 (no direct effect expected):** weight decay does not restore dead units or prevent the loss spike; with
  normalization layers the network becomes (partly) scale-invariant, and then this paper's tau_epoch also sets the
  effective step size of the normalized weights.
- **Our results (I002 screen, 2026-12-14; E012-E014, validation, final weights, 3 seeds each):** at lr 4e-3, tau_epoch
  of 25.6, 2.56 and 1.28 epochs at the peak lr (wd 1e-3, 1e-2, 2e-2) gave val BCE 0.44990, 0.43990 and 0.42623,
  against 0.46016 at 256 epochs (wd 1e-4). The best is the shortest timescale tried, at the one-epoch end of the
  paper's range, so the optimum is not bracketed; E020 tests 0.64 epochs (wd 4e-2). Decay of 1e-2 or more also left
  no dead unit in the unnormalized 5x512 (the control's last hidden layer: 96-97% dead), contrary to the I003 note
  above (`analysis/i002_screen_diagnosis.py`).

- Our results (E047, 2026-12-20; validation rows without a training twin, kept EMA-1): compared with an unscaled decay
  across dataset sizes. For E035's BatchNorm MLP on the first 312,500 to 5M training rows, decay scaled as 2e-2 x 10M/n
  (tau_epoch held at its 10M value) read +0.0009 to +0.0056 above the unscaled 2e-2 at every size, one unscaled seed per
  size (sign test p 0.031; the differences at 312,500 and 625,000 rows are within seed noise) (E047, Results; technique
  `stronger-decoupled-weight-decay-under-adamw-against-multi-ep`).

## Citation

```bibtex
@inproceedings{Wang2024HowTS,
  title = {How to set AdamW's weight decay as you scale model and dataset size},
  author = {Xi Wang and Laurence Aitchison},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {267},
  year = {2025},
  eprint = {2405.13698},
  archivePrefix = {arXiv}
}
```

Card year set from 2024 (arXiv) to 2025 on 2026-12-17 to match the venue (ICML 2025) and the BibTeX entry; the key keeps the
year labmind assigned.
