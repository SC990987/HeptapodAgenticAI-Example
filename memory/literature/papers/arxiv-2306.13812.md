---
type: paper
id: arxiv:2306.13812
title: Maintaining Plasticity in Deep Continual Learning
authors: [Shibhansh Dohare, J. Fernando Hernandez-Garcia, Parash Rahman, A. Rupam
    Mahmood, Richard S. Sutton]
year: 2023
venue: null
doi: null
url: https://arxiv.org/abs/2306.13812v3
code: null
datasets: [Online Permuted MNIST, Continual ImageNet, Slowly-Changing Regression,
  Slippery Ant]
tags: [loss-of-plasticity, dead-units, continual-backprop, unit-reset, l2, shrink-and-perturb,
  dropout, adam, not-tabular]
relevance: medium
status: read
ingested: '2026-12-15'
version: v3
categories: [cs.LG]
source_sha256: 012b5762628c304f4a02e576b8fe846449470bbc4236972aa27da6437717e292
bibtex_source: manual
---

## TL;DR


> Abstract (verbatim): Modern deep-learning systems are specialized to problem settings in which training occurs once and then never again, as opposed to continual-learning settings in which training occurs continually. If deep-learning systems are applied in a continual learning setting, then it is well known that they may fail to remember earlier examples. More fundamental, but less well known, is that they may also lose their ability to learn on new examples, a phenomenon called loss of plasticity. We provide direct demonstrations of loss of plasticity using the MNIST and ImageNet datasets repurposed for continual learning as sequences of tasks. In ImageNet, binary classification performance dropped from 89% accuracy on an early task down to 77%, about the level of a linear network, on the 2000th task. Loss of plasticity occurred with a wide range of deep network architectures, optimizers, activation functions, batch normalization, dropout, but was substantially eased by L2-regularization, particularly when combined with weight perturbation. Further, we introduce a new algorithm -- continual backpropagation -- which slightly modifies conventional backpropagation to reinitialize a small fraction of less-used units after each example and appears to maintain plasticity indefinitely.

Summary: read Sec. "Understanding Loss of Plasticity" (l.427-519), "Existing Deep-Learning Methods for Mitigating Loss
of Plasticity" (l.519-670), the continual-backpropagation section (l.670-947) and the PPO appendix (l.1294-1381). In
continual learning (a new permutation of MNIST every 60,000 images, 800 tasks), plain backpropagation loses plasticity
while the share of dead ReLU units, the weight magnitude and the loss of effective rank grow. L2 keeps weights small but
increases dead units; shrink-and-perturb reduces them; online normalization helps early and then accumulates dead
units; dropout makes things worse. Continual backpropagation re-initializes a small fraction of low-utility units per
step, and with Adam it resets the moments and the step count of the re-initialized weights. For I003 the setting is
continual (non-stationary) learning over many tasks, not one stationary task.

## Claims

- **Dead units grow with loss of plasticity** (Sec. "Understanding ...", l.451): "For the step size of 0.01, up to
  25\% of units die after 800 tasks." Network: three hidden layers of 2000 ReLU units, SGD, Kaiming initialization
  (l.388-391, l.586).
- **L2 shrinks weights but adds dead units** (l.618): "While $L^2$-regularization reduces the average weight magnitude
  of the network, it increases the percentage of dead units and decreases the effective rank."
- **Shrink-and-perturb reduces dead units** (l.619-621): it "stops the weight magnitude from continually increas-ing.
  Moreover, it also reduces the percentage of dead units."
- **Normalization is not a guarantee over long training** (l.635): "In the later tasks, the network trained using online
  normalization has a higher percentage of dead units and a lower effective rank than the network trained using
  backpropagation." Caption of Fig. `fig:alternate-mnist` (l.581): online normalization "starts having dead units after
  around 200 tasks, even though it was explicitly designed to avoid the problem of dead units."
- **Dropout hurts, more so at larger p** (l.602): "the higher the dropout probability, the faster and sharper the drop
  in performance"; (l.628) "Surprisingly, dropout resulted in a higher loss of plasticity than backpropagation."
- **Resetting units under Adam** (App. "Continual PPO", l.1320-1322): "Whenever continual backpropagation resets a
  weight, we set its estimated gradient and squared gradient to zero." and "whenever continual backpropagation resets a
  weight, we set its timestep parameter to zero." Algorithm `alg:cbp-adam` gives beta1 0.9, beta2 0.99 as example values
  (l.1348).

## Methods and algorithms

Continual backpropagation (Sec. l.670-947): each step, in every layer, a fraction rho (replacement rate) of hidden
units with the lowest utility among those older than the maturity threshold m are re-initialized from the initial
distribution, with outgoing weights set to zero. Utility = contribution utility (running average of |h - mean(h)|
times the summed magnitude of the outgoing weights) times adaptation utility (inverse of the summed magnitude of the
incoming weights). Example values: replacement rate 1e-4, decay 0.99, maturity 1000 (Algorithm `alg:cbp-adam`). Under
Adam, the reset weights' moments and step count are zeroed (l.1320-1322).

## Mathematical formulations

Contribution utility c_{l,i,t} as a running average with decay eta of |h_{l,i,t} - f_hat_{l,i,t}| sum_k |w_{l,i,k,t}|
(Eq. `eq:contribution-util`); the overall utility multiplies it by the adaptation utility, 1 / sum_j |w_{l-1,j,i,t}|
(Fig. caption, l.724).

## Architecture

Online Permuted MNIST: fully connected, three hidden layers of 2000 ReLU units and ten outputs (l.586); PPO on Slippery
Ant: two hidden layers of 256 units each for policy and value networks (l.1208).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Online Permuted MNIST | 800 tasks, each a new pixel permutation of the 60,000 images, one pass, online SGD on cross-entropy (l.388-391) | stated |
| Selection of each method's hyperparameters | highest average accuracy over the 800 tasks (l.594) | stated |
| Runs | 30 independent runs, plus or minus one standard error (caption l.581) | stated |
| PPO optimizer | Adam, betas (0.9, 0.999) (App. "Continual PPO", l.1310) | stated |
| L2 and S&P coefficients | best of a grid; S&P uses the best L2 coefficient (l.1020) | stated |

## Published results

Effects are in figures (Fig. `fig:alternate-mnist`, `fig:perm-mnist`, `fig:rl-result`); the text gives the dead-unit
share for backpropagation (up to 25% after 800 tasks at step size 0.01, l.451) and the qualitative ordering of the
methods (l.581, l.600-635). Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. The paper studies non-stationary training over hundreds of tasks; dead units accumulate slowly over tasks. In I003
   the data are stationary and a whole layer dies within one or two epochs after a loss spike, so the paper's evidence
   on which remedy helps need not transfer.
2. Whether L2 here includes the biases is not stated in the text read ("proportional to the $\ell^2$-norm of the
   weights of the network", l.532); the I003 finding that decay on the weights alone leaves a dead unit behind a
   negative bias cannot be compared directly.
3. The finding that dropout increases loss of plasticity (l.628) parallels I003's dropout trigger only loosely: the
   paper measures plasticity over tasks, not a collapse.

## Ideas to test

- **Reset dead units with their Adam state** (needs code, as for ReDo, card arxiv:2302.12902): if units are recycled,
  zero the Adam moments and the per-parameter step count of the reset weights (l.1320-1322); PyTorch's AdamW keeps one
  step count per tensor, so a per-row reset of the step count needs a custom optimizer. A repair, not a prevention.
- **Shrink-and-perturb** (needs code: add small Gaussian noise to the weights at each step on top of decay): reduced
  dead units in the paper's continual setting; untested in stationary training. Low priority for I003.

## Citation

```bibtex
@Article{Dohare2023MaintainingPI,
 author = {Shibhansh Dohare and J. Fernando Hernandez-Garcia and Parash Rahman and A. Rupam Mahmood and Richard S. Sutton},
 booktitle = {arXiv.org},
 journal = {ArXiv},
 title = {Maintaining Plasticity in Deep Continual Learning},
 volume = {abs/2306.13812},
 year = {2023}
}
```

Author names corrected by hand on 2026-12-17 (reference check of I003's report) to the arXiv record's; the rest of the entry is Semantic Scholar's.
