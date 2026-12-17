---
type: paper
id: arxiv:2612.17786
title: Do Dead Units Stay Dead? A Unit-Level Study of Loss of Plasticity
authors: [Yating Fang, Hao Wang, Ahmed Aziz Ezzat]
year: 2026
venue: null
doi: null
url: https://arxiv.org/abs/2612.17786v1
code: null
datasets: ['Continual ImageNet (2,000 two-class tasks from downsampled ImageNet)']
tags: [loss-of-plasticity, dead-units, adam, resnet, batch-norm, weight-decay, collapse,
  not-tabular, preprint]
relevance: medium
status: read
ingested: '2026-12-15'
version: v1
categories: [cs.LG]
source_sha256: d1642a16b7c962c01767ac8941537b2c5861857db6f5a68d1d4c7b2029193026
bibtex_source: arxiv
---

## TL;DR

> Abstract (verbatim): Networks trained on a long sequence of tasks lose plasticity, the ability to learn new ones. A common hypothesis, behind remedies that reset units, is that units die and stay dead. We test it on continual ImageNet, the benchmark of Dohare et al. (2024), by following every unit of the last hidden layer through every task. Surprisingly, we find that under the benchmark's own optimizer, stochastic gradient descent (SGD) with momentum, units that go silent do not stay silent: after 98% of switch-offs, the unit is active again within ten tasks. Past the end of Dohare et al.'s published curve, the network nevertheless collapses, its accuracy suddenly falling to chance level with that layer emptied. However, for most of the run, the network loses plasticity gradually even though its units keep coming back, and the switch-offs themselves do not control the time of the collapse. More specifically, an intervention that halves their number does not delay it. Instead, the timing of the collapse depends on how the output head is reset at each task, and with the head never reset, the network falls to chance more than ten times sooner. Beyond SGD, under Adam, a return still follows most switch-offs, while most of the layer goes silent. We conclude that, under the benchmark's own optimizer, dead units come and go, and the dead-unit hypothesis describes how a run ends rather than the gradual loss of plasticity that precedes it. By contrast, how the head is reset has a large and, to our knowledge, unreported influence on when the network collapses. Dead units should therefore be followed individually rather than summarized by a count, and the reset of the head varied and reported.

Summary: read the setup (l.123-215), "The Network Still Falls to Chance, and the Fall Is Sudden" (l.272-325), the
switch-off tests of Sec. 5 (l.336-361), "Varying the Network, the Optimizer and a Unit's Inputs" (l.432-490), and
appendices "The Residual Network" (l.1010-1046), "Adam, Block by Block" (l.1272-1365) and "How Deep Strictly Dead Units
Sit" (l.1367-1390). On continual ImageNet (a CNN with two fully connected hidden layers of 128 ReLU units, SGD with
momentum), units of the last hidden layer switch off and mostly come back, yet after more than a thousand tasks the
network falls suddenly to chance with that layer emptied. Under Adam a silent majority of the layer forms and strictly
dead units rarely return. Halving the switch-offs does not delay the fall; weight decay 1e-5 prevents it without
stopping them. In a ResNet-20 with batch norm an inner layer goes silent while the head reads around it through the
shortcut, and no run falls; the same ResNet without normalization falls to chance early. For I003: a published case
of a collapse with a layer emptied, of Adam keeping dead units dead, and of a shortcut making a dead layer harmless;
continual image classification, not one stationary tabular task, and a v1 preprint.

## Claims

- **The fall is sudden and the layer is emptied** (Sec. 4, l.275-277): "in most runs, the layer goes from half its
  level or more to empty, or nearly, within a task or two." On the authors' build (l.287-289): "Of the 40 runs, 39
  collapse: 38 fall to chance, between tasks 1,238 and 1,801"; (l.296-297) "At the emptying, accuracy is 0.505, and a
  median of 116.5 of the 128 units are strictly dead."
- **Halving the switch-offs does not delay the fall** (Sec. 5, l.348-355): "A step-size ramp over each task's first
  250 updates halves the switch-offs (3.28 a task, against 7.50 in its control runs ...)"; the pre-registered paired
  test "finds no delay: ... the median paired difference is \(-126\) tasks (earlier under the ramp), with a 99\%
  interval from \(-225\) to \(+163\) that includes zero and excludes the predicted delay of 200 tasks or more".
- **Weight decay prevents the fall without stopping the switch-offs** (l.355-361): under weight decay 1e-5 "units keep
  switching off, still in bursts at the start of each task: 7.01 a task, against 7.83 in its control runs. Yet none of
  the ten runs falls to chance in 2,000 tasks, and over tasks 1,500 to 1,999, when the runs without it are at chance,
  their accuracy is 0.873." The authors credit the protective effect of decay to Dohare et al. (card arxiv:2306.13812).
- **Under Adam dead units rarely come back** (Sec. 6, l.465): "Under Adam most switch-offs are still followed by a
  return, but a silent majority forms as well." (App. I, l.1329-1332): "Of the times a unit is strictly dead at a task
  end, 0.025 find it active ten tasks later and 0.059 after 100 ... Under SGD with momentum the pooled share after 100
  tasks is 0.667". The authors had predicted no such pool (l.472).
- **Adam's dead units sit deeper** (App. J, l.1378-1380, descriptive): "The median \(z\) is 3.62 under Adam, against
  1.30 under SGD with momentum (median depth 2,867 against 6.36, and median movement 783 against 4.77, each in its own
  optimizer's pre-activation scale)." Depth is how far below zero a unit's largest pre-activation over the reference
  images sits (l.1376-1377). The authors: "it is a description, and it says nothing about why" (l.1372).
- **A shortcut lets the head read around a dead layer** (App. D, l.1036-1042): "Late in the run, between tasks 1,100
  and 1,999, the inner layer of the last block goes silent (50 to 64 of its 64 channels) and the second block's partly,
  while the channels the head reads stay at 61 to 64 of 64 working through the shortcut. Accuracy erodes from 0.78 to
  0.75, with no fall by task 2,000. Our reading, from this one network, is that a dead hidden layer does not end
  plasticity when the head can read around it."
- **Without normalization the ResNet falls** (App. D, l.1044-1046): "At step size 0.01 this network erodes from task 0
  and falls to chance at tasks 112 to 278 in 10 of 10 runs, with the weight norms of its layers at 1.2 to 4.6 times
  their starting values."
- **Fixed inputs keep a dead unit dead** (Sec. 6, l.480-484): on Dohare et al.'s regression task under plain SGD at
  batch size one, "a first-layer unit that goes silent between two changes of the task does not fire again before the
  next change. It gets no gradient (Property 1), and its inputs are fixed".

## Methods and algorithms

Following every unit of the last hidden layer on a fixed set of 500 reference images (l.157-164). Definitions
(l.166-180): silent if it fires on at most 5 of the 500 reference images; strictly dead if silent and zero on all
1,200 training images of the task; a switch-off is working, then silent for at least 1,000 updates; a run falls to
chance when the 20-task mean test accuracy drops below 0.52; the layer empties at the first task end with 8 or fewer
active units. Interventions (Table `tab:5`, l.942-975): step-size ramp, four head-reset variants, weight decay, a cap
on the weight norms, Adam, two ResNet-20s. Predictions written down before each group of runs (App. A; l.210-213).

## Mathematical formulations

Property 1 (l.185-187): \frac{\partial \ell}{\partial w_i} = \frac{\partial \ell}{\partial h_i}\;\mathbf{1}[a_i(x) > 0]\; z(x):
a unit that fires on none of a task's training images gets no gradient from that task. Property 2 (l.198-200): with
a zeroed head, \partial \ell / \partial h = W^\top (p(x) - e_y) = 0, so no gradient reaches the layers below.

## Architecture

Original network: three convolutional layers, two fully connected hidden layers of 128 ReLU units, a linear two-way
head (l.131-132). ResNet-20: three stages of three basic blocks, widths 16, 32 and 64, global average pooling, linear
head, with batch normalization or without (l.1012-1014).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| Benchmark | 2,000 two-class tasks; 3,000 updates per task (1,200 training images seen 250 times); scored on 100 held-out images per class (l.125-127) | stated |
| Minibatch | 100 (App. B, l.921) | stated |
| Data | the authors' own build from downsampled ImageNet, channels standardized; also ten runs on the released data (l.139-155) | stated |
| Optimizer (default) | SGD with momentum 0.9, no weight decay, step size 0.01; nothing reset at a task change but the head, which is zeroed (l.133-135) | stated |
| Adam arm | step size 1e-4, the smallest of four in a pilot on early accuracy; Adam's state kept across tasks; ten runs (l.1274-1276) | stated |
| Adam betas, eps | not in the text read | unknown |
| Weight decay arms | 1e-5 (head zeroed); 1e-4 with the head never reset (Table `tab:5`, l.964, l.970) | stated |
| ResNet-20 arms | with batch norm at step size 0.03, without at 0.01, each picked by a pilot rule (l.972-974) | stated |
| Runs | 40 of the original protocol (ten seeds, four groups); ten per changed setting (l.207-210) | stated |
| Pre-registration | 53 predictions for continual ImageNet: 33 held, 13 failed, 7 unresolved (l.212-213) | stated |

## Published results

Not on this project's task (continual image classification, accuracy); no benchmarks file. Numbers used above:

| Quantity | Value | Location |
|---|---|---|
| Runs collapsing, original protocol (own build) | 39 of 40; 38 fall to chance at tasks 1,238-1,801 | l.287-289 |
| At the emptying (medians of 40 runs) | accuracy 0.505; 116.5 of 128 units strictly dead | l.296-297 |
| Step-size ramp vs control | switch-offs 3.28 vs 7.50 a task; fall delay -126 tasks, 99% interval [-225, +163] | l.348-355 |
| Weight decay 1e-5 | switch-offs 7.01 vs 7.83 a task; 0 of 10 runs fall in 2,000 tasks; accuracy 0.873 over tasks 1,500-1,999 | l.356-359 |
| Strictly dead units active 100 tasks later | Adam 0.059, SGD with momentum 0.667 (pooled over ten runs each) | l.1330-1332 |
| Adam, units silent / strictly dead at task ends (of 128), accuracy | tasks 0-249: 8.59 / 6.52, 0.820; 250-499: 105.24 / 80.51, 0.765; 750-999: 114.70 / 89.19, 0.702 (medians) | Table `tab:6`, l.1293-1301 |
| ResNet-20 with BN | 61-64 of 64 channels the head reads stay working; accuracy 0.78 to 0.75; no fall by task 2,000 | l.1036-1041 |
| ResNet-20 without normalization | falls to chance at tasks 112-278 in 10 of 10 runs | l.1044-1046 |

## Ambiguities and reproduction notes

1. Setting: continual learning with a new two-class task every 3,000 updates and the head zeroed at each task; I003 is
   one stationary task with no reset, and its collapses come within an epoch or two of a rise of the training loss,
   not after a thousand tasks. Which results transfer is my judgement, not the paper's.
2. Under Adam the order "the layer empties, then the network falls" does not hold (l.1353-1357): the last hidden layer
   has 8 or fewer active units at 84 to 203 of 1,100 task ends per run without a fall. Two classes may need few units;
   in I003 a wholly dead layer gives a constant output.
3. The Adam arm uses one step size (1e-4) and keeps Adam's state across tasks; its betas and eps are not in the text
   read. The depth comparison of App. J mixes optimizer, step size and head size (l.1371-1372).
4. ResNet-20 with and without batch norm ran at different step sizes (0.03 and 0.01, l.1012-1014), so the effect of
   normalization is confounded with the step size; the shortcut reading is "from this one network" (l.1041-1042).
5. A v1 preprint (December 2026); no venue in the arXiv record.

## Ideas to test

- **Residual connections with normalization** (config only: `model.residual: true` with `model.norm: batch` or
  `layer`): the ResNet-20 with batch norm kept its head reading 61-64 of 64 working channels through the shortcut
  while an inner layer went silent, with no fall in 2,000 tasks (l.1036-1042); without normalization it fell to chance
  in 10 of 10 runs (l.1044-1046; other step size, Ambiguity 4). In I003 units die only in hidden layers 2-8 (issue
  record), all 512-to-512, which the project's residual switch covers.
- **Against unit-count fixes as prevention** (ReDo, continual backprop; cards arxiv:2302.12902, arxiv:2306.13812):
  halving the switch-offs did not delay the fall here (l.348-355). Keep recycling as a repair, ranked low.
- **Adam keeps dead units dead** (l.1329-1332, l.1378-1380): consistent with I003's dead units never recovering at
  weight decay 1e-4; it argues for preventing the death (normalization, smaller steps after a spike) over hoping for a
  return.
- Result in this project (I003, E027, 2026-12-16): residual connections with LayerNorm at depth 8 left 0 of 3 seeds collapsing where 3 of 3 controls collapsed (card arxiv:1603.05027, Ideas).

## Citation

```bibtex
@article{Fang2026Do,
  title = {Do Dead Units Stay Dead? A Unit-Level Study of Loss of Plasticity},
  author = {Yating Fang and Hao Wang and Ahmed Aziz Ezzat},
  year = {2026},
  eprint = {2612.17786},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
