---
type: paper
id: arxiv:2309.14322
title: Small-scale proxies for large-scale Transformer training instabilities
authors:
- Mitchell Wortsman
- Peter J. Liu
- Lechao Xiao
- Katie Everett
- Alex Alemi
- Ben Adlam
- John D. Co-Reyes
- Izzeddin Gur
- Abhishek Kumar
- Roman Novak
- Jeffrey Pennington
- Jascha Sohl-dickstein
- Kelvin Xu
- Jaehoon Lee
- Justin Gilmer
- Simon Kornblith
year: 2023
venue: ICLR 2024
doi: null
url: https://arxiv.org/abs/2309.14322v2
code: null
datasets: [C4]
tags: [transformer, training-stability, qk-layernorm, warmup, weight-decay, mup, learning-rate,
  research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG]
source_sha256: a06a1a5ab465cd735c641b40ebdf7548eea977c672d9505ea262ff15d189c55e
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Teams that have trained large Transformer-based models have reported training instabilities at large scale that did not appear when training with the same hyperparameters at smaller scales. Although the causes of such instabilities are of scientific interest, the amount of resources required to reproduce them has made investigation difficult. In this work, we seek ways to reproduce and study training stability and instability at smaller scales. First, we focus on two sources of training instability described in previous work: the growth of logits in attention layers (Dehghani et al., 2023) and divergence of the output logits from the log probabilities (Chowdhery et al., 2022). By measuring the relationship between learning rate and loss across scales, we show that these instabilities also appear in small models when training at high learning rates, and that mitigations previously employed at large scales are equally effective in this regime. This prompts us to investigate the extent to which other known optimizer and model interventions influence the sensitivity of the final loss to changes in the learning rate. To this end, we study methods such as warm-up, weight decay, and the $μ$Param (Yang et al., 2022), and combine techniques to train small models that achieve similar losses across orders of magnitude of learning rate variation. Finally, to conclude our exploration we study two cases where instabilities can be predicted before they emerge by examining the scaling behavior of model activation and gradient norms.

Small decoder transformers (C4, about 1e5 steps) reproduce the instabilities of large ones at high learning rates:
attention-logit growth, fixed by qk-layernorm, and output-logit divergence, fixed by z-loss or weight decay. Longer
warm-up, weight decay independent of the learning rate and qk-layernorm reduce the sensitivity of the final loss to
the learning rate; muParam keeps the best learning rate fixed across widths but "does not improve loss". For HIGGS:
these interventions widen the band of usable learning rates; E034's check found no instability between 1e-3 and 4e-3
and a flat optimum (0.90114 to 0.90265), so they promise little at the current size and matter when the network is
widened or deepened. Read 2026-12-19: Abstract, Secs. Experimental set-up, LR sensitivity, Attention logit growth,
Output logit divergence, Warm-up, Independent weight decay, Scaling width vs depth, muParam, Additional
interventions.

## Claims
- **qk-layernorm lets small models train at higher learning rates.** "the maximum learning rate at which small models
  can be trained increases when using qk-layernorm. Without qk-layernorm, the learning rate at which models diverge
  becomes smaller with increasing model size. By contrast, models with qk-layernorm exhibit considerably lower LR
  sensitivity and train to low loss at high learning rates." (Sec. Attention logit growth, l.307-333). *Shown* (Fig.
  `fig:qkln-lrs`).
- **z-loss or weight decay fixes output-logit divergence.** "instability related to output logit divergence occurs in
  models with no weight decay regardless of scale, and z-loss resolves this instability. Weight decay also mitigates
  this instability for the larger models we test." (Sec. Output logit divergence, l.333-347). *Shown*.
- **Longer warm-up helps.** "a longer warm-up period reduces LR sensitivity. This is most clear for the larger models"
  (Sec. Warm-up, l.356-402); caption: "Longer warm-up reduces LR sensitivity and loss, especially for the larger
  models we test." *Shown* (Fig. `fig:warmup-lrs`).
- **Weight decay independent of the learning rate reduces sensitivity.** "Parameterizing weight decay independently
  of learning rate reduces LR sensitivity [...] it is not common practice in the default AdamW implementations of
  PyTorch" (Sec. Independent weight decay, l.402-416). *Shown* (Fig. `fig:coupled-lrs`).
- **muParam fixes the optimal learning rate across width, not the loss.** "$\mu$Param does succeed in stabilizing the
  optimal LR at the scale we test. However, $\mu$Param does not improve loss or reduce LR sensitivity in our
  experiments." (Sec. muParam, l.433-460). *Shown* (Fig. `fig:mup-yesqk`).
- **Depth raises sensitivity faster than width.** "scaling depth increases LR sensitivity at a faster rate than
  scaling width. However, at the largest scale we test, independently scaling depth produces a model with lower
  validation loss." (Sec. Scaling width vs. depth, l.416-433). *Shown*.

## Methods and algorithms
LR sensitivity: $\mathbb{E}_{\eta\in[a,b]}[\min(\ell(\mathcal{A}(\eta)), \ell_0) - \ell^*]$ over learning rates
{3e-4, ..., 3e-1} (Sec. LR vs loss curves, l.251-268). qk-layernorm: LayerNorm on queries and keys per head before the
dot product. z-loss: auxiliary $\log^2 Z$ with coefficient 1e-4. Independent decay: $\theta \gets \theta - s_t(\eta\Delta
- \lambda\theta)$ instead of PyTorch's $\theta \gets \theta - s_t\eta(\Delta - \lambda\theta)$. muParam (simple): the
learning rate of linear layers scaled by base-fan-in / fan-in.

## Mathematical formulations
- Attention logit $z_{ij} = \langle q_i, k_j\rangle/\sqrt{d_h}$ (Sec. Attention logit growth).
- Independent decay as above (Sec. Independent weight decay).

## Architecture
GPT-2-style pre-norm decoder-only transformers with qk-layernorm by default, no biases, rotary positions, GELU MLP of
width 4d, models from about 1e6 to 1.2e9 non-embedding parameters (Sec. Experimental set-up, l.224-251).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | C4, sequences of 512 tokens, batch 256 | stated |
| optimizer | AdamW beta1 0.9, beta2 0.95, eps 1e-8, gradient clipping at norm 1; independent decay 1e-4 (0.1 when not independent); z-loss 1e-4 | stated |
| schedule | linear warm-up 5e3 steps, cosine to 1e-5, 1e5 total steps | stated |
| precision | bfloat16 on TPUs | stated |
| seeds | not stated in the sections read | unknown |

## Published results
Results are curves of final validation loss against learning rate (Figs. `fig:qkln-lrs`, `fig:warmup-lrs`,
`fig:coupled-lrs`, `fig:mup-yesqk`, `fig:scale-lrs`); no table of numbers in the sections read, and none is copied
here. Language modelling loss; not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. The instabilities appear at learning rates far above E034's (1e-2 to 3e-1 against 1e-3 to 4e-3) and with 512-token
   sequences; with 8 tokens per event, attention-logit growth may need much larger norms to matter. Unmeasured here.
2. The paper measures sensitivity, not the best loss; an intervention that flattens the curve need not lower its
   minimum, so these results do not predict a gain at E034's selected rate.

## Ideas to test
- **Only with a wider or deeper E034:** qk-layernorm per head and a muParam (simple) learning-rate rule (lr of each
  linear layer times base fan-in / fan-in) to carry the 2e-3 of width 64 to width 128 or 256 without a new three-point
  check; or, simpler, a two-point check at the wider size (about 0.46 h per 10-epoch point at width 64, more when
  wider). Expected gain at the current size: none detectable.

## Citation

```bibtex
@Article{Wortsman2023SmallscalePF,
 author = {M. Wortsman and Peter J. Liu and Lechao Xiao and Katie E. Everett and Alexander A. Alemi and Ben Adlam and John D. Co-Reyes and Izzeddin Gur and Abhishek Kumar and Roman Novak and Jeffrey Pennington and Jascha Narain Sohl-Dickstein and Kelvin Xu and Jaehoon Lee and J. Gilmer and S. Kornblith},
 booktitle = {International Conference on Learning Representations},
 journal = {ArXiv},
 title = {Small-scale proxies for large-scale Transformer training instabilities},
 volume = {abs/2309.14322},
 year = {2023}
}
```
