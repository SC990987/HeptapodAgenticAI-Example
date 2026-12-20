---
type: paper
id: arxiv:2509.14786
title: Pre-training under infinite compute
authors: [Konwoo Kim, Suhas Kotha, Percy Liang, Tatsunori Hashimoto]
year: 2026
venue: ICLR 2026
doi: null
url: https://arxiv.org/abs/2509.14786v1
code: https://github.com/marin-community/marin/tree/suhas/data-efficiency
datasets: [DCLM (200M-1.6B seed tokens)]
tags: [data-constrained, multi-epoch, overfitting, weight-decay, adamw, ensembles,
  distillation]
relevance: high
status: read
ingested: '2026-12-14'
version: v1
categories: [cs.LG]
source_sha256: f3015ed1501cd5efc3e393aed812e2a5cb316cb76009b1a9482cc26697bef9e6
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): Since compute grows much faster than web text available for language model pre-training, we ask how one should approach pre-training under fixed data and no compute constraints. We first show that existing data-constrained approaches of increasing epoch count and parameter count eventually overfit, and we significantly improve upon such recipes by properly tuning regularization, finding that the optimal weight decay is $30\times$ larger than standard practice. Since our regularized recipe monotonically decreases loss following a simple power law in parameter count, we estimate its best possible performance via the asymptote of its scaling law rather than the performance at a fixed compute budget. We then identify that ensembling independently trained models achieves a significantly lower loss asymptote than the regularized recipe. Our best intervention combining epoching, regularization, parameter scaling, and ensemble scaling achieves an asymptote at 200M tokens using $5.17\times$ less data than our baseline, and our data scaling laws predict that this improvement persists at higher token budgets. We find that our data efficiency gains can be realized at much smaller parameter counts as we can distill an ensemble into a student model that is 8$\times$ smaller and retains $83\%$ of the ensembling benefit. Finally, our interventions designed for validation loss generalize to downstream benchmarks, achieving a $9\%$ improvement for pre-training evals and a $17.5\times$ data efficiency improvement over continued pre-training on math mid-training data. Our results show that simple algorithmic improvements can enable significantly more data-efficient pre-training in a compute-rich future.

Summary: language models trained for many epochs on a fixed corpus with AdamW overfit when either the epoch count or
the parameter count grows, which is the pattern of I002 (E009: 120 epochs worse; E010: 5x1024 worse). Tuning weight
decay jointly with lr and epochs (optimal values 0.8-3.2 against the default 0.1) restores monotone improvement with
model size; ensembles of independently trained models do better still. Evidence from language modelling (validation
loss), not tabular data.

## Claims
- **Epochs and parameters both overfit at the default decay** (Sec. "Evaluating existing data-constrained recipes",
  l.396): "for sufficiently high epoch counts, the models start overfitting and loss starts increasing"; and (l.398)
  "the 1.4B model performs worse than the 600M model". Train loss falls while validation loss rises (Appendix
  "Overfitting analysis", l.722: "increasing epoch count monotonically decreases train loss but eventually results
  in validation loss going up"). *Shown* (Figs. `fig:sketch-chinchilla-fails`, `fig:train-loss`).
- **Much larger weight decay fixes it** (Sec. "Regularized parameter scaling", l.408): "We find that
  over-parametrized models need much higher weight decay, over $30\times$ larger than the standard practice of $0.1$
  (Figure~\ref{fig:chinchilla-comparison}, right table)." *Shown* by a coordinate-descent search for locally optimal
  lr, epochs and weight decay.
- **More over-parameterized, more decay** (Appendix "Weight decay.", l.712): "More over-parametrized models require a
  larger amount of regularization ($3.2$ vs $1.6$). Without optimally tuning weight decay, one may draw the incorrect
  conclusion that larger models are worse than smaller models in the data-constrained setting." *Shown*.
- **Higher decay allows a higher lr and more epochs** (same paragraph): "higher weight decay enables a higher optimal
  learning rate and epoch count". *Shown* (contrast of Figs. `fig:sketch-chinchilla-fails` and
  `fig:chinchilla-comparison`).
- **High-decay runs lag early and win late** (l.714): "Though the train and validation losses decrease much slower at
  the start of training with high weight decay, they decrease rapidly by the end of training, eventually beating the
  run with low weight decay. [...] suggests that we should only look at the performance at the end of training."
  *Shown* (Fig. `fig:weight-decay-trajectories`).
- **Decay delays the overfitting point and lowers it** (App. F.2 "Hyperparameter tuning", under F, downstream task
  details, l.826): "adding heavy regularization with weight decay (with a fixed learning rate of 3e-3) shifts the
  overfitting point based on validation loss to the right and down." *Shown* (Fig. `fig:wd-overfit-benchmark`, left).
  Overfitting is postponed and smaller, not shown to vanish. The epoch axis is the length of separate runs, each
  annealed to zero before its loss is reported (Sec. 2.1, l.396; App. A, l.627), not the epoch within one run: the
  best run length is 16 epochs at decay 1.6 against 8 at decay 0.1, and decay 1.6 ends lower at every length from 1
  to 128 epochs (read off the figure; reference check of the I003 report, 2026-12-16).
- **Ensembles beat the regularized single model** (Sec. "Scaling member count instead of parameter count", l.444):
  ensemble asymptote 3.34 against 3.43 for the regularized recipe; members do best with "the same learning rate,
  half weight decay, and double epoch count relative to the optimal single model hyperparameters" (Appendix
  "Hyperparameter tuning for ensembles", l.741). *Shown*.
- **Ensemble distillation keeps most of the ensemble's gain** (Sec. "Reducing final parameter count via ensemble
  distillation", l.541): "Despite the $8\times$ smaller inference compute budget, our distillation procedure attains
  a loss of $3.36$, preserving $83\%$ of the ensemble improvement over the regularized 300M model loss of $3.57$".
  The student is trained from scratch on the real tokens mixed with tokens sampled from an 8-ensemble of 300M models
  (loss 3.32), l.536-541. *Shown* for language modelling only (added 2026-12-17, objective 2 literature scan).

## Methods and algorithms
Coordinate descent over a discretized grid of lr (1 or 3 times a power of 10), epoch count (powers of 2) and weight
decay (0 or 0.1 x 2^k), stopping at "locally optimal" settings (Appendix "Locally optimal hyperparameters", l.657-676);
power-law fits in parameter count with an asymptote; ensembles average the logits of K independently trained models.

## Mathematical formulations
- Scaling law with asymptote (Sec. "Regularized parameter scaling"): L(D, N) = A_D / N^alpha_D + E_D; fitted
  L(200M, N) = 0.05 / N^1.02 + 3.43 (N in billions).

## Architecture
Llama-style decoder-only transformers of 150M, 300M, 600M and 1.4B parameters (Table `tab:model_configs`, l.634):
SiLU activations, untied embeddings, rotary positions, context 4096.

## Training protocol and hyperparameters
- Optimizer: "AdamW, either with a default of $0.1$ or a tuned weight decay", beta1 0.9, beta2 0.95, eps 1e-8,
  gradient norm clipped at 1 (Appendix "Pre-training algorithm.", l.626). *Stated*. Whether the decay is multiplied by
  the lr (torch convention) is *unknown* from the text; the released Marin code would settle it.
- Schedule: cosine with warm-up over the first 1% of training, decaying to 0; lr tuned for every experiment; losses
  reported only after the anneal (l.627). *Stated*.
- Data: 200M seed tokens of DCLM (also 419M, 838M, 1.6B); fixed validation set of 1024 sequences; one fixed
  permutation reused across epochs (l.631). *Stated*.
- Tuned values at 200M tokens (Fig. `fig:chinchilla-comparison` table, `figures/sketch-chinchilla-comparison.tex`):
  150M: lr 3e-3, 16 epochs, wd 0.8; 300M: 3e-3, 16, 1.6; 600M: 1e-3, 8, 3.2; 1.4B: 1e-3, 8, 3.2. *Stated*.
- Batch size: not stated for the main recipe in the sections read (*unknown*); an ablation finds "smaller batch sizes
  are better" down to 64 for 1-epoch training at wd 0.1 (Fig. `fig:sketch-pushing-hparams` caption). *Stated*.
- Seeds: asymptote sensitivity over 3 seeds, "vary by at most $0.02$ loss" (l.415). *Stated*.

## Published results
Validation loss on a held-out i.i.d. DCLM set (l.388; the paper states no unit), not tabular, not AUC; nothing comparable with this project's metrics, nothing
added to `benchmarks/`. Asymptotes at 200M tokens: regularized recipe 3.43 (l.415); 300M-member ensembles 3.34 (l.444),
3.27 with ensemble-tuned hyperparameters (l.455); asymptotes vary by at most 0.02 over 3 seeds (l.415).

## Ambiguities and reproduction notes
1. Weight decay convention: the text gives values (0.1-3.2) but not whether they multiply the learning rate. Their
   transfer to torch's AdamW for this project is therefore by ratio ("30 times the default", "more parameters, more
   decay"), not by value.
2. The batch size of the main recipe is not in the sections read, so their tau_epoch (card arxiv:2405.13698) cannot be
   computed.
3. Language-model pre-training on 200M tokens with models of 150M-1.4B parameters is far more over-parameterized
   per training example than a 1.07M-parameter MLP on 10M rows; the direction of the effect transfers more safely than
   its size.

## Ideas to test
- **I002: stronger weight decay, read at the end of training (2026-12-14).** The paper's two failure modes match
  I002's: more epochs (E009: 120 epochs, -0.0177 final val AUC) and more parameters (E010: 5x1024, -0.0187) make the
  final model worse at the default decay, and a decay much larger than the default fixes both in their setting
  (l.408, l.712). Arms: wd 1e-3 and 1e-2 at lr 4e-3 (sizes from card arxiv:2405.13698, Ideas to test), config only,
  0.3 h per seed. Read them at the final weights only: high-decay runs lag early and overtake late (l.714), so a
  per-epoch peak comparison would favour the control. Decay "shifts the overfitting point to the right and down"
  (l.826), where the overfitting point is the run length beyond which a longer run, annealed to zero, ends at a
  higher validation loss (separate runs, l.396, l.627), not a point within one run (corrected 2026-12-16; Claims).
  So a 40-epoch pass does not show how the best decay fares over 120 epochs; the issue's condition (fixed-weight
  gap, or a 120-epoch arm of the best decay, about 0.9 h per seed) applies.
- **Re-test width and length after the decay is tuned:** "Without optimally tuning weight decay, one may draw the
  incorrect conclusion that larger models are worse" (l.712). E010's verdict on 5x1024 holds for wd 1e-4 only.
- **Ensembles:** if seed ensembles become the final model, members may want about half the single-model decay and
  twice the epochs (l.741); the project's two lr-4e-3 seeds already gained +0.0064 val AUC together (E006 Analysis,
  card arxiv:2410.24210).
- **I003:** no direct bearing (the collapse is an optimization failure, not overfitting).

## Citation

```bibtex
@inproceedings{Kim2025PretrainingUI,
  title = {Pre-training under infinite compute},
  author = {Konwoo Kim and Suhas Kotha and Percy Liang and Tatsunori Hashimoto},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2026},
  url = {https://openreview.net/forum?id=ck0aZTAnwK},
  eprint = {2509.14786},
  archivePrefix = {arXiv}
}
```

Card year set from 2025 (arXiv) to 2026 on 2026-12-17 to match the venue (ICLR 2026) and the BibTeX entry; the key keeps the
year labmind assigned.
