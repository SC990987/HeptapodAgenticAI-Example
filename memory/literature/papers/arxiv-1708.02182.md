---
type: paper
id: arxiv:1708.02182
title: Regularizing and Optimizing LSTM Language Models
authors: [Stephen Merity, Nitish Shirish Keskar, Richard Socher]
year: 2017
venue: null
doi: null
url: https://arxiv.org/abs/1708.02182v1
code: null
datasets: []
tags: [iterate-averaging, asgd, early-stopping, validation-noise]
relevance: medium
status: read
ingested: '2026-12-10'
version: v1
categories: [cs.CL, cs.LG, cs.NE]
source_sha256: 5240bfd8957ba872087c7f6483f52abb3b2269dc7585688afbf0a980d4a20e42
---

## TL;DR

> Abstract (verbatim): Recurrent neural networks (RNNs), such as long short-term memory networks (LSTMs), serve as a fundamental building block for many sequence learning tasks, including machine translation, language modeling, and question answering. In this paper, we consider the specific problem of word-level language modeling and investigate strategies for regularizing and optimizing LSTM-based models. We propose the weight-dropped LSTM which uses DropConnect on hidden-to-hidden weights as a form of recurrent regularization. Further, we introduce NT-ASGD, a variant of the averaged stochastic gradient method, wherein the averaging trigger is determined using a non-monotonic condition as opposed to being tuned by the user. Using these and other regularization strategies, we achieve state-of-the-art word level perplexities on two data sets: 57.3 on Penn Treebank and 65.8 on WikiText-2. In exploring the effectiveness of a neural cache in conjunction with our proposed model, we achieve an even lower state-of-the-art perplexity of 52.8 on Penn Treebank and 52.0 on WikiText-2.

AWD-LSTM language models trained with NT-ASGD: constant-rate SGD whose iterate averaging is switched on by a
patience rule on validation perplexity, instead of stopping or cutting the learning rate. Removing NT-ASGD costs
about 6 perplexity points on PTB. For I001 it is the published answer to "early stopping fires on validation
noise": use the patience trigger to start averaging, not to stop.

## Claims
- **ASGD returns the average after a trigger.** ASGD "takes steps identical to equation (sgd) but instead of
  returning the last iterate as the solution, returns $\frac{1}{(K-T+1)} \sum_{i=T}^K w_i$, where $K$ is the total
  number of iterations and $T<K$ is a user-specified averaging trigger." (Sec. Optimization). *Definition*.
- **When to trigger.** "Ideally, averaging needs to be triggered when the SGD iterates converge to a steady-state
  distribution [Mandt et al.]"; "instead of averaging immediately after the validation metric worsens, we propose a
  non-monotonic criterion that conservatively triggers the averaging when the validation metric fails to improve for
  multiple cycles [...] Given that the choice of triggering is irreversible, this conservatism ensures that the
  randomness of training does not play a major role in the decision." (Sec. Optimization, source.tex l.234).
  *Stated*.
- **Settings.** "setting L to be the number of iterations in an epoch and n=5 worked well across various models and
  data sets" (Sec. Optimization); constant learning rate throughout ("the algorithm uses a constant learning rate
  throughout the experiment", same section). *Stated*.
- **Averaging beats learning-rate halving with the same trigger.** Ablation: without NT-ASGD, PTB validation / test
  perplexity 66.3 / 63.7 vs 60.0 / 57.3 for the full model; WT2 73.3 / 69.7 vs 68.6 / 65.8 (Table
  `table:ablation-ptb`). "For the model using SGD with learning rate reduced by 2 using the same nonmonotonic
  fashion, there is a significant degradation in performance. This stands as empirical evidence regarding the
  benefit of averaging of the iterates. Using a monotonic criterion instead also hampered performance." (Sec. Model
  Ablation Analysis). *Shown*, single runs.

## Methods and algorithms
NT-ASGD (Algorithm `alg:asgd`): every L iterations compute validation perplexity v; once t > n and v exceeds the
minimum of the last n logged values, set the trigger T to the current iteration; return the average of iterates
since T.

## Mathematical formulations
SGD step $w_{k+1} = w_k - \gamma_k \hat\nabla f(w_k)$ (Eq. `eq:sgd`); output $\frac{\sum_{i=T}^k w_i}{k-T+1}$ (Algorithm
`alg:asgd`).

## Architecture
3-layer weight-dropped LSTM language models on Penn Treebank and WikiText-2 (Sec. Experiment Details).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| optimizer | SGD without momentum, constant learning rate, then averaging after the trigger (Sec. Optimization) | stated |
| trigger | logging interval L = one epoch, non-monotone interval n = 5 (Sec. Optimization) | stated |
| runs | single numbers in Table `table:ablation-ptb` | stated (no spread given) |

## Published results
Table `table:ablation-ptb`: AWD-LSTM (tied) PTB 60.0 / 57.3, WT2 68.6 / 65.8 (validation / test perplexity); without
NT-ASGD 66.3 / 63.7 and 73.3 / 69.7; without fine-tuning 60.7 / 58.8 and 69.1 / 66.0. Not on this project's task.

## Ambiguities and reproduction notes
- Language modeling with LSTMs and SGD without momentum; the transfer to momentum 0.99 and a tanh MLP is untested.
- "Fine-tuning" (a second averaged run restarted from the averaged weights) adds a further gain in their ablation; not
  needed for I001.

## Ideas to test
- **Patience trigger starts averaging (I001).** Keep the paper's patience rule (MonitorBased, 1e-5, N = 10, which
  first fires at epochs 67 / 92 on E001's runs) but use its first trigger to start a running average of epoch-end
  weights instead of stopping. Cost: none beyond the continuation run; it reuses the trigger E001 already logs as
  `es_trigger`. The question it answers: does averaging from the first trigger reach the annealed run's AUC sooner?

## Citation

```bibtex
@article{Merity2017Regularizing,
  title = {Regularizing and Optimizing LSTM Language Models},
  author = {Stephen Merity and Nitish Shirish Keskar and Richard Socher},
  year = {2017},
  eprint = {1708.02182},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```
