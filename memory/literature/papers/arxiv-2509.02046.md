---
type: paper
id: arxiv:2509.02046
title: Fantastic Pretraining Optimizers and Where to Find Them
authors: [Kaiyue Wen, David Hall, Tengyu Ma, Percy Liang]
year: 2025
venue: International Conference on Learning Representations (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2509.02046v3
code: null
datasets: [DCLM-baseline, StarCoder V2, ProofPile 2, C4 validation]
tags: [optimizer, muon, soap, adamw, benchmarking, research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v3
categories: [cs.LG, cs.AI, stat.ML]
source_sha256: 11e1972192b716420f39471e312decfb102bd746f489e9c88e2eb2a8b6e62c8a
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): AdamW has long been the dominant optimizer in language model pretraining, despite numerous claims that alternative optimizers offer 1.4 to 2x speedup. We posit that two methodological shortcomings have obscured fair comparisons and hindered practical adoption: (i) unequal hyperparameter tuning and (ii) limited or misleading evaluation setups. To address these two issues, we conduct a systematic study of ten deep learning optimizers across four model scales (0.1B-1.2B parameters) and data-to-model ratios (1-8x the Chinchilla optimum). We find that fair and informative comparisons require rigorous hyperparameter tuning and evaluations across a range of model scales and data-to-model ratios, performed at the end of training. First, optimal hyperparameters for one optimizer may be suboptimal for another, making blind hyperparameter transfer unfair. Second, the actual speedup of many proposed optimizers over well-tuned baselines is lower than claimed and decreases with model size to only 1.1x for 1.2B parameter models. Thirdly, comparing intermediate checkpoints before reaching the target training budgets can be misleading, as rankings between two optimizers can flip during training due to learning rate decay. Through our thorough investigation, we find that all the fastest optimizers such as Muon and Soap, use matrices as preconditioners -- multiplying gradients with matrices rather than entry-wise scalars. However, the speedup of matrix-based optimizers is inversely proportional to model scale, decreasing from 1.4x over AdamW for 0.1B parameter models to merely 1.1x for 1.2B parameter models.

Eleven optimizers against a carefully tuned AdamW on Llama-style language models of 0.1-1.2B parameters at 1-8 times
the Chinchilla data budget, every optimizer tuned by coordinate descent and compared at the end of training. The
matrix-preconditioned ones (Muon, Soap, Kron, Scion) were fastest, but their speedup over tuned AdamW was at most
1.4x (130M parameters), about 1.3x at 0.3-0.5B and 1.1x at 1.2B, and grew with the data budget. For HIGGS: the
honest size of an optimizer change is "the same AUC in fewer epochs", i.e. at most what AdamW gains from about 1.4
times as many epochs, which q018's curves will bound. Read 2026-12-19: Abstract, Secs. General experimental setup,
Phases I and II, Results 0.1-0.5B and 1.2B, Common phenomena, Conclusion; Tables `tab:adamw-sweep-example-full`,
`tab:benchmark`.

## Claims
- **Speedups over tuned AdamW are modest and shrink with size.** "the speedup of matrix-based optimizers is inversely
  proportional to model scale, decreasing from 1.4$\times$ over AdamW for 0.1B parameter models to merely 1.1$\times$
  for 1.2B parameter models" (Abstract). *Shown* (Figs. `fig:speedup`, `fig:case`).
- **No 2x.** "no method achieves $2\times$ step-wise acceleration claimed in previous literature" (Sec. Results on
  0.1B-0.5B, l.514-563); the disparity is attributed "to the better-tuned baseline". *Shown*.
- **Speedups grow with the data budget.** "The speedup ratio increases with data budget yet decreases with model size";
  at 8x Chinchilla the advantage shifts from Muon to Soap and Kron, and at 16x (300M) "Muon is no longer the optimal
  optimizer" (same section; Sec. Results on 1.2B, High data-to-model ratio). *Shown*.
- **Tuning and end-of-training comparisons matter.** "a single tweak to the learning-rate schedule with peak learning
  rate 6e-4 in the GPT-3 recipe \cite{brown2020languagemodelsfewshotlearners} can produce nearly a 2$\times$ speedup"
  (Sec. Phase I, l.342-369); "comparing intermediate checkpoints before reaching the target training budgets can be
  misleading, as rankings between two optimizers can flip during training due to learning rate decay" (Abstract).
  *Shown*.
- **Similar generalization.** "the evaluation losses and training losses follow roughly the same trend for all
  optimizers at the regimes we experimented on" (Sec. Common phenomena, l.672-692). *Shown*.

## Methods and algorithms
Phase I: one-at-a-time coordinate descent over every hyperparameter grid (accept a change if the validation loss
improves by more than 3e-3) in six settings; Phase II: re-tune only the scaling-sensitive hyperparameters (for AdamW:
learning rate, warm-up, weight decay, batch size; for Muon: learning rate); Phase III: fit hyperparameter scaling laws
to extrapolate to 1.2B. Speedup: the ratio of AdamW tokens needed to reach an optimizer's loss (Sec. Methodology).
Muon: Nesterov momentum followed by five Newton-Schulz iterations that orthogonalize the update, applied to all
matrices except the embedding and the head (Sec. General experimental setup).

## Mathematical formulations
- AdamW: $w_{t+1} = w_t - \eta\frac{m_t}{\sqrt{v_t}+\epsilon} - \eta\lambda w_t$.
- Muon: $w_{t+1} = w_t - \eta\,\mathrm{NS}^{(5)}(\beta_2\tilde m_t + (1-\beta_2)g_t)$, $\mathrm{NS}(M) = M(aM + bM^\top M
  + c(M^\top M)^2)$ as written in the source.

## Architecture
Llama-style decoders of 130M, 300M, 520M and 1.2B parameters, 32 layers, sequence length 4,096 (Table
`tab:model-configs`).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | DCLM-baseline, StarCoder V2, ProofPile 2 (Llama3 tokenizer); budgets 1, 2, 4, 8 (and 16) times 20 tokens per parameter | stated |
| metric | C4/EN validation loss at the end of training; downstream accuracies | stated |
| tuning | coordinate descent per optimizer (Phase I), scaling-sensitive re-tuning (Phase II) | stated |
| example AdamW optimum (130M, 1x) | lr 0.008, wd 0.1, warm-up 2000, clip 2, batch 128, beta2 0.98, eps 1e-10 (Table `tab:adamw-sweep-example-full`) | stated |
| hardware | TPU v5, fp32 parameters, bf16 activations | stated |
| seeds | not stated in the sections read | unknown |

## Published results
Speedup over tuned AdamW (Abstract; Sec. Results): at most 1.4x (130M), about 1.3x for larger models up to 520M, about
1.1x at 1.2B for NAdamW, Muon and Soap. 1.2B at 8x Chinchilla, average downstream accuracy (Table `tab:benchmark`):
AdamW 67.15, NAdamW 66.70, Muon 66.98. Language modelling; not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. The speedup is a step or token ratio at matched loss, not a gain at a fixed budget; at a fixed budget the gain
   equals what the baseline would get from proportionally longer training, which depends on how far the baseline
   still is from its plateau.
2. The models (0.1-1.2B parameters, 32 layers) are three orders of magnitude larger than E034 (0.2M parameters, 4
   layers, 8 tokens). The trend with size (smaller models, larger speedups) would favour E034, the trend with data
   budget too (HIGGS sees each row 40 times); both are extrapolations.
3. Seeds per point are not stated in the sections read, so a 1.1x speedup is hard to separate from noise.

## Ideas to test
- **Muon or Soap on E034's matrices: only if q018's 40-epoch curves are still rising at the end.** Bound before
  running: a speedup of 1.3-1.4x is worth at most what AdamW gains between epochs 28-30 and 40 of the screen (read
  from q018's EMA curves, though a schedule fitted to fewer epochs would end higher). Muon on 64x64 and 64x256
  matrices is cheap in FLOPs, but on MPS the five Newton-Schulz iterations per matrix add kernel launches; cost about
  60 lines and a timing check. Expected val-AUC gain: unknown, bounded as above.

## Citation

```bibtex
@Article{Wen2025FantasticPO,
 author = {Kai-Yue Wen and D. Hall and Teng-Yu Ma and Percy Liang},
 booktitle = {International Conference on Learning Representations},
 journal = {ArXiv},
 title = {Fantastic Pretraining Optimizers and Where to Find Them},
 volume = {abs/2509.02046},
 year = {2025}
}
```
