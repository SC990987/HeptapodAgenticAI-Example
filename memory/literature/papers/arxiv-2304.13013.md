---
type: paper
id: arxiv:2304.13013
title: Stable and low-precision training for large-scale vision-language models
authors: [Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, Ari Morcos, Ali Farhadi,
  Ludwig Schmidt]
year: 2023
venue: NeurIPS 2023 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2304.13013v2
code: null
datasets: [LAION (CLIP pre-training), ImageNet (zero-shot evaluation)]
tags: [adamw, loss-spikes, update-clipping, beta2, training-instability, not-tabular]
relevance: high
status: read
ingested: '2026-12-15'
version: v2
categories: [cs.LG, cs.CV]
source_sha256: 52a3c7d67069fa56eb3eec2bebbf9f24f2e07c009570ef7cba6446d969a028a8
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): We introduce new methods for 1) accelerating and 2) stabilizing training for large language-vision models. 1) For acceleration, we introduce SwitchBack, a linear layer for int8 quantized training which provides a speed-up of 13-25% while matching the performance of bfloat16 training within 0.1 percentage points for the 1B parameter CLIP ViT-Huge -- the largest int8 training to date. Our main focus is int8 as GPU support for float8 is rare, though we also analyze float8 training through simulation. While SwitchBack proves effective for float8, we show that standard techniques are also successful if the network is trained and initialized so that large feature magnitudes are discouraged, which we accomplish via layer-scale initialized with zeros. 2) For stability, we analyze loss spikes and find they consistently occur 1-8 iterations after the squared gradients become under-estimated by their AdamW second moment estimator. As a result, we recommend an AdamW-Adafactor hybrid which avoids loss spikes when training a CLIP ViT-Huge model and outperforms gradient clipping at the scales we test.

Summary: only the stability half (Sec. "Stability", source l.552-783, App. l.1152-1269) was read. In CLIP ViT
training with AdamW, loss spikes follow 1-8 iterations after the second-moment estimate u_t of the patch-embedding
weights under-estimates the squared gradient (per-tensor RMS_t = sqrt(E[g^2/u]) >> 1, the "stuck-in-the-past"
scenario). Lowering beta2 from 0.999 removes the spikes but slows learning; per-tensor update clipping (StableAdamW:
divide the tensor's lr by max(1, RMS_t)) removes them and beats global gradient-norm clipping at 1 in zero-shot
accuracy. For I003 it names the exact optimizer state our dead units end in (u near 0) as the precondition of a
catastrophically large update; the setting (1B-parameter vision transformers) is far from a 5x512 tabular MLP.

## Claims

- **The stuck-in-the-past scenario** (Sec. "On beta2 and an out-of-date second moment estimator", l.673-676):
  "Consider the case where the gradient magnitudes have been historically very small for some parameters so
  $1/\left(\sqrt{u_t} + \epsilon\right)$ is large for those parameters. If, then, at iteration $t$ those parameters
  suddenly receive a larger gradient signal the update can be catastrophically big." Stated as a mechanism, attributed
  to Section 5 of Adafactor (card arxiv:1804.04235).
- **beta2 trade-off** (l.680): "If $\beta_2$ is too large then $u_t$ can become out-of-date and no longer a good
  estimator for $g_t^2$, resulting in per-parameter scaling that is too large." Shown in figures (no numbers in text):
  (l.615-617) "We find that loss spikes increase when increasing model size ..., batch size ..., or learning rate ...
  However, we also find that loss spikes can be avoided by reducing the $\beta_2$ hyperparameter for in AdamW. On the
  other hand, if $\beta_2$ is reduced too much then learning is slowed which results in worse performance".
- **RMS spikes predict loss spikes, in one layer only** (l.707-708): "28 out of 30 detected loss spikes follow an RMS
  spike by 1-8 iterations, while the probability that a loss spike follows an RMS spike by chance is only 1\%.
  Moreover, we find that the same predictive relationship does not exist for the RMS in other transformer layers."
  Per model (App. "RMS Spikes precede Loss Spikes", l.1167-1168): ViT-Huge 14 of 15 (chance < 1%), ViT-Large 13 of 15
  (chance 1.0%); for a middle layer "\emph{none} of the loss spikes follow RMS spikes" (l.1174).
- **Spikes despite warm-up** (l.571): "In contrast with~\citet{shazeer2018adafactor}, who only observe instabilities
  without warmup, we observe instabilities despite a long warmup period." (5k of 20k iterations, l.603.)
- **Update clipping beats gradient clipping** (Sec. "StableAdamW", l.743-745): "StableAdamW (i.e., AdamW + update
  clipping) outperforms these aforementioned interventions for CLIP ViT-Huge. While gradient clipping and update
  clipping both remove instability, update clipping performs better in terms of zero-shot ImageNet accuracy. With
  update or gradient clipping, higher $\beta_2$ such as 0.99 tends to perform better." Gradient clipping was at
  global norm 1; footnote (l.742): "We observed instability when trying 2 instead of 1. We did not tune this further".
  Shown in Figure `fig:stableadamw` only (no numbers in the text).
- **Not helpful** (App. Q&A, l.1187): "We tried porting other features from AdaFactor to AdamW such as the $\beta_2$
  schedule but did not find them to help".

## Methods and algorithms

- StableAdamW (Algorithm `alg:adamw`, l.643-663): AdamW with bias correction folded into beta1, beta2 (as in Adafactor
  Sec. 7.1); for each tensor, RMS_t = sqrt(E[g_t^2 / u_t]) over the tensor's elements, then the tensor's step size is
  eta_t = alpha_t / max(1, RMS_t); the update is theta_t = theta_{t-1} - eta_t lambda theta_{t-1} - eta_t v_t /
  (sqrt(u_t) + eps). Note that the decoupled weight decay is scaled by the clipped eta_t too.
- Per-tensor rather than global RMS (l.739): "A modification we make is to compute and divide learning rate by
  $\max(\mathsf{RMS}_t, 1)$ independently for each tensor, which is for implementation convenience."
- Division guard (App. "Implementation considerations", l.1202-1204): RMS_t = sqrt(E[g_t^2 / maximum(u_t, eps^2)]),
  with the AdamW eps = 1e-6.
- Spike heuristics (App., l.1160-1163): RMS spike = RMS_t >= 2.3; loss spike = loss above its running mean by 3.2
  running standard deviations (l.1160; no window length given for the running mean and standard deviation); the
  first 1000 iterations ignored; events within 10 iterations merged, each dated from its earliest iteration (l.1162);
  a loss spike counted only "if there are multiple deviations in an interval of 10, which indicates that loss has
  meaningfully spiked" (l.1163).

## Mathematical formulations

RMS_t = sqrt(E[g_t^2 / u_t]) (Algorithm `alg:adamw`, l.658); eta_t = alpha_t / max(1, RMS_t) (l.660);
theta_t = theta_{t-1} - eta_t lambda theta_{t-1} - eta_t v_t / (sqrt(u_t) + eps) (l.661).

## Architecture

CLIP with ViT image towers (ViT-Large, ViT-Huge; ViT-Huge has about 1B parameters, l.134), a layer norm after the
patch embedding (l.606). Not an MLP; no tabular data.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Data | LAION, OpenCLIP; zero-shot ImageNet accuracy (l.600) | stated |
| Length | 20k iterations, first 5k linear warm-up, then cosine decay (l.602-603) | stated |
| Batch, lr, decay | batch 16384, lr 2e-3, weight decay 0.2 (l.607) | stated |
| Gradient clipping | none unless stated; the logit scale is clipped (l.605) | stated |
| Patch dropout | 0.5 (l.602) | stated |
| AdamW eps | 1e-6 (l.1204) | stated |
| beta2 values | ablated, including 0.99 and the PyTorch default 0.999 (figure captions) | stated |
| Seeds | not given; the figures appear to show one run per setting | inferred (from figures and text) |

## Published results

The intervention comparisons (beta2, gradient clipping, update clipping) are given in figures only
(`fig:spikes_model`, `fig:spikes_batch`, `fig:spikes_lr`, `fig:stableadamw`); the text gives no accuracies or spike
counts per intervention. The quantified results are the spike-prediction counts: 28 of 30 loss spikes preceded by an
RMS spike of the patch embedding within 1-8 iterations (l.707); ViT-Huge 14 of 15 (76 RMS spike events; chance < 1%,
l.1167), ViT-Large 13 of 15 (chance 1.0%, l.1168); 0 for a middle transformer layer (l.1174). Not on this project's
task; no benchmarks file.

## Ambiguities and reproduction notes

1. The prose (l.733) says Adafactor "divides the learning rate for iteration $t$ by $1 / \max(\mathsf{RMS}_t , 1)$",
   which read literally would multiply it; Algorithm `alg:adamw` (l.660) divides the step size by max(1, RMS_t), and
   l.735 says the effect "is to slow training". Resolved: divide by max(1, RMS_t).
2. Seeds and run-to-run variation are not reported, and the effect of each intervention on accuracy is only in
   figures, so the size of "outperforms" cannot be quoted.
3. Where the out-of-date estimator matters differs from I003: in CLIP it is the first (patch-embedding) layer only
   (l.572, l.708), whereas our dead units are in hidden layers 2-8 and never in layer 1. Whether the mechanism
   transfers to deep layers of an MLP is untested by the paper.
4. In this paper u_t is out of date because gradients were small and then grow. In I003 the second moment of a dead
   unit's weights decays to 0 (issue I003, Diagnosis), which is that precondition in its extreme form; whether a dead
   or near-dead unit's revival produced the spike that killed the layer is my inference, not measured in our runs.
5. How large the out-of-date steps are (my arithmetic, not in the paper; PyTorch AdamW long after the start, so the
   bias corrections are about 1). For a weight whose m and v have decayed to about 0 (I003's dead units) and whose
   gradient g then returns and stays, the k-th step is lr (1 - beta1^k) / sqrt(1 - beta2^k) per element instead of
   about lr: at beta1 0.9 and beta2 0.999 it is 3.16 lr at k = 1, 6.53 at k = 10 (peak 6.57 at k = 12), 3.24 at
   k = 100 and 1.26 at k = 1000; at beta2 0.99, 1.00 lr at k = 1 and a peak of 2.13 at k = 13; at beta2 0.95, 0.45 lr
   at k = 1 and a peak of 1.10 at k = 20. The paper's per-tensor RMS_t uses the updated u_t, so a fresh element
   contributes g^2 / u_t = 1 / (1 - beta2) (1000 at beta2 0.999, 20 at 0.95); if a fraction f of a tensor is fresh
   and the rest has g^2 / u_t near 1, RMS_t = sqrt(1 + 999 f) at beta2 0.999: 1.72 for one row of a 512x512 matrix
   (f = 1/512), 10.0 at f = 0.1, 22.4 at f = 0.5 and 31.6 at f = 1. Per-tensor clipping therefore barely slows a
   single reviving unit but strongly slows a layer whose rows revive together.

## Ideas to test

- **Replay a collapse with per-tensor RMS_t logged** (diagnostic, no new model): RMS_t = sqrt(mean(g^2 /
  max(u_t, eps^2))) per weight matrix at every step around the jump of a deterministic replay of a collapsing run (E015 s1 collapses by
  epoch 7; issue I003 notes that training is deterministic per configuration and seed). Tests whether an out-of-date second moment precedes our spikes and
  in which layer. A few lines in the training loop; cost of the replay epochs only.
- **StableAdamW (per-tensor update clipping)**: needs code (each weight tensor in its own parameter group, or a
  custom step); one extra elementwise pass over the 1.1-1.9M parameters per step, small next to forward and backward
  at batch 1024 but to be timed on MPS. Expected effect on I003: removes the large step that follows a revival of
  near-dead units if RMS_t of that tensor rises; with a few reviving rows in a 512x512 matrix the tensor-wide mean may
  rise little (my inference), so a per-row variant may be needed.
- **Lower beta2 (0.99 or 0.95)**: config only (`optim.betas`). The paper reports spikes avoided at lower beta2 but
  slower learning if lowered too much; with clipping, 0.99 did better than lower values (l.745).
- **Global gradient clipping at norm 1**: config only (`train.grad_clip: 1.0`); removed instability here but lost
  accuracy against update clipping (l.744).
- Result in this project (I003, E023, 2026-12-16): the three replayed collapses logged RMS_t per tensor at every step. In none did a weight matrix reach RMS_t >= 2.3 in the 8 steps before the loss onset; the RMS spiked on the step of the loss spike itself (lead 0; up to 28.33 in E020 s3). The one collapse with the predictive pattern was a depth-8 run (E023's seed 3), in the output layer (RMS_t >= 2.3 at 19 of the 30 steps before step 40,580), not counted by the rule. StableAdamW stays set aside in I003 (E023, rule 2): untested, not refuted.

## Citation

```bibtex
@inproceedings{Wortsman2023StableAL,
  title = {Stable and low-precision training for large-scale vision-language models},
  author = {Mitchell Wortsman and Tim Dettmers and Luke Zettlemoyer and Ari Morcos and Ali Farhadi and Ludwig Schmidt},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2023},
  eprint = {2304.13013},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the arXiv comment "NeurIPS 2023"; Semantic Scholar agrees (Neural Information Processing Systems).
