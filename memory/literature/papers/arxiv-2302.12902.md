---
type: paper
id: arxiv:2302.12902
title: The Dormant Neuron Phenomenon in Deep Reinforcement Learning
authors: [Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro, Utku Evci]
year: 2023
venue: ICML 2023 (arXiv comment)
doi: null
url: https://arxiv.org/abs/2302.12902v2
code: null
datasets: [Arcade Learning Environment (Atari), MuJoCo, CIFAR-10 (10K-sample analysis)]
tags: [dormant-neurons, dead-units, neuron-reset, reinforcement-learning, plasticity,
  not-tabular]
relevance: medium
status: read
ingested: '2026-12-15'
version: v2
categories: [cs.LG]
source_sha256: 021e095dd51776875afcc16667875d75802014f8138bf7d3d52c4f6cd026610c
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): In this work we identify the dormant neuron phenomenon in deep reinforcement learning, where an agent's network suffers from an increasing number of inactive neurons, thereby affecting network expressivity. We demonstrate the presence of this phenomenon across a variety of algorithms and environments, and highlight its effect on learning. To address this issue, we propose a simple and effective method (ReDo) that Recycles Dormant neurons throughout training. Our experiments demonstrate that ReDo maintains the expressive power of networks by reducing the number of dormant neurons and results in improved performance.

Summary: read the analysis (`source/3.analysis.tex`), method (`source/4.method.tex`), results (`source/5.results.tex`)
and appendix parts on activations, hyperparameters and the supervised analysis (`source/8.appendix.tex`). A neuron is
tau-dormant when its mean absolute activation, normalized by the layer's mean, is at most tau; ReDo checks every F
steps and re-initializes a dormant neuron's incoming weights and zeroes its outgoing weights. In deep RL (DQN, DrQ,
SAC) it removes most dormant neurons and avoids the collapse at high replay ratios. The paper ties the phenomenon to
non-stationary targets; in supervised CIFAR-10 with fixed targets dormant neurons decrease. For I003 (stationary
supervised data, a whole layer dying within an epoch) it is a repair for units already dead, not a cure of the cause.

## Claims

- **Definition** (`source/3.analysis.tex` l.7-12): score s_i = E|h_i(x)| / ((1/H) sum_k E|h_k(x)|); "We say a neuron
  $i$ in layer $\ell$ is {\bf $\tau$-dormant} if $s^\ell_i \leq \tau$."
- **Non-stationary targets cause it, fixed targets do not** (`3.analysis.tex` l.68): "the number of dormant neurons
  {\em decreases} over time with fixed targets, but {\em increases} over time with non-stationary targets" (CNN on
  10,000 CIFAR-10 samples trained by SGD, 3 seeds, Fig. `fig:non_stationary_targets`; setup `8.appendix.tex` l.133).
- **Dormant neurons stay dormant** (`3.analysis.tex` l.104): "once a neuron becomes dormant, it remains that way for the
  rest of training", and pruning them does not change returns (l.105).
- **ReDo** (`source/4.method.tex` l.7): "periodically check in all layers whether any neurons are $\tau$-dormant; for
  these, reinitialize their incoming weights and zero out the outgoing weights. The incoming weights are initialized
  using the original weight distribution."
- **Not specific to ReLU** (`4.method.tex` l.28; `8.appendix.tex` l.298): "using leaky ReLU slightly decreases the
  number of dormant neurons but does not mitigate the issue" (negative slope 0.01).
- **A lower learning rate helps partly** (`5.results.tex` l.41): "a lower learning rate reduces the number of dormant
  neurons and improves performance. However, percentage of dormant neurons is still high and using {\em ReDo} with a
  high replay ratio and the default learning rate obtains the best performance."
- **Recycling the wrong neurons hurts** (`5.results.tex` l.106): selecting random or the most active neurons "hinders
  learning and causes performance collapse."

## Methods and algorithms

Algorithm `alg:redo` (`4.method.tex` l.32-49): every F steps, for each neuron with s_i <= tau, re-initialize the
incoming weights from the initial distribution and set the outgoing weights to 0, so the network output is unchanged
when tau = 0. Scores are estimated on a minibatch of 64 (`8.appendix.tex` l.33). Alternatives tried (scaling incoming
weights by the mean norm of live neurons, random outgoing weights) did as well or worse (`4.method.tex` l.11).

## Mathematical formulations

s_i^l = E_x|h_i^l(x)| / ((1/H^l) sum_k E_x|h_k^l(x)|) (Eq. `eqn:neuronScore`, `3.analysis.tex` l.8-11).

## Architecture

Nature-DQN CNN (512 hidden units in the dense layer), the IMPALA ResNet, and SAC MLPs (`5.results.tex` l.20-22;
`8.appendix.tex` l.26-29). No tabular MLP.

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Optimizer (DQN, DrQ) | Adam, eps 1.5e-4 (`8.appendix.tex` l.19-20) | stated |
| Recycling period | 1000 steps (DQN, DrQ; `8.appendix.tex` l.31); 200,000 in another table (l.108) | stated |
| tau | 0.025 in the default setting, 0.1 otherwise (`8.appendix.tex` l.32; `5.results.tex` l.24) | stated |
| Seeds | 5 per DQN experiment, 10 for DrQ and SAC; IQM with 95% stratified bootstrap CIs (`5.results.tex` l.25) | stated |
| Adam moments of recycled neurons | not stated in the text read | unknown |
| Weight decay baseline | grid 1e-6 to 1e-3, best 1e-5 (`8.appendix.tex` l.127) | stated |

## Published results

Effects are in figures (IQM of human-normalized scores over 17 Atari games, 5 seeds; Fig. `fig:IQM_RR`,
`fig:IQM_RR1_baselines`); the text gives no numbers for them. No tabular or supervised-learning result for ReDo
itself. Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. Stored source: `literature_src/2302.12902v2/source.tex` is the ICML template example paper, so `labmind lit
   sections` shows the template; the paper is in `literature_src/2302.12902v2/source/` (files 1-8). This card's
   locations point to those files.
2. Whether ReDo resets Adam's moments for a recycled neuron is not stated in the text read. Under Adam it matters for
   I003: a dead unit's outgoing column has a second moment near 0, so once the recycled unit is active again the first
   updates of that column are about (1 - beta1)/sqrt(1 - beta2), about 3 times the lr per element (my arithmetic, the
   stuck-in-the-past case of card arxiv:2304.13013).
3. The paper's cause (non-stationary targets) does not hold for I003's fixed binary labels; in its own supervised
   check, dormant neurons decrease with fixed targets. I003's units die in bursts tied to a loss spike, so recycling
   treats the consequence.
- Source index (2026-12-16, reference check of the I003 report): `labmind lit sections`, `read` and `tables` for this
  paper read `example_paper.tex`, the ICML template shipped with the source, not the paper. The paper is `main.tex` and
  its section files (`1.introduction.tex` to `8.appendix.tex`) in `literature_src/2302.12902v2/source/`, the files
  this card cites; check claims there.

## Ideas to test

- **ReDo on the hidden layers** (needs code: a periodic check on a training sample, re-initialize the incoming row and
  bias, zero the outgoing column, and reset that row's and column's Adam moments). Cost: one forward pass of 64-1024
  rows every F steps, negligible. Expected effect on I003: a run that loses a layer could regain it instead of ending
  at a constant output, but the jump in AUC (0.23-0.37 within an epoch) would still occur; it does not prevent the
  spike. Rank below the fixes that act on the cause.

## Citation

```bibtex
@inproceedings{Sokar2023TheDN,
  title = {The Dormant Neuron Phenomenon in Deep Reinforcement Learning},
  author = {Ghada Sokar and Rishabh Agarwal and Pablo Samuel Castro and Utku Evci},
  booktitle = {International Conference on Machine Learning (ICML)},
  series = {Proceedings of Machine Learning Research},
  volume = {202},
  pages = {32145--32168},
  year = {2023},
  eprint = {2302.12902},
  archivePrefix = {arXiv}
}
```

Entry written by hand on 2026-12-17 (reference check of I003's report): Semantic Scholar returns an @Article with the venue only in booktitle, which BibTeX ignores. Authors and title from the arXiv record; venue from the arXiv comment "Oral at ICML 2023"; pages 32145-32168 from Semantic Scholar, confirmed with the volume on the PMLR page proceedings.mlr.press/v202/sokar23a.html (PMLR 202:32145-32168).
