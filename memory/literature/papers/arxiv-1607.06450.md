---
type: paper
id: arxiv:1607.06450
title: Layer Normalization
authors: [Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton]
year: 2016
venue: null
doi: null
url: https://arxiv.org/abs/1607.06450v1
code: null
datasets: [permutation-invariant MNIST, other non-tabular tasks (RNN language and
    vision)]
tags: [layer-norm, normalization, feed-forward, invariance, not-tabular]
relevance: medium
status: read
ingested: '2026-12-15'
version: v1
categories: [stat.ML, cs.LG]
source_sha256: 92caacef47fb7bb66ac9ff17ac8fa8c8143b2094716f0376e50018135a223ecc
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Training state-of-the-art, deep neural networks is computationally expensive. One way to reduce the training time is to normalize the activities of the neurons. A recently introduced technique called batch normalization uses the distribution of the summed input to a neuron over a mini-batch of training cases to compute a mean and variance which are then used to normalize the summed input to that neuron on each training case. This significantly reduces the training time in feed-forward neural networks. However, the effect of batch normalization is dependent on the mini-batch size and it is not obvious how to apply it to recurrent neural networks. In this paper, we transpose batch normalization into layer normalization by computing the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a single training case. Like batch normalization, we also give each neuron its own adaptive bias and gain which are applied after the normalization but before the non-linearity. Unlike batch normalization, layer normalization performs exactly the same computation at training and test times. It is also straightforward to apply to recurrent neural networks by computing the normalization statistics separately at each time step. Layer normalization is very effective at stabilizing the hidden state dynamics in recurrent networks. Empirically, we show that layer normalization can substantially reduce the training time compared with previously published techniques.

Summary: read "Layer normalization" (l.203-218), "Invariance under weights and data transformations" (l.241-288),
"Permutation invariant MNIST" (l.522-539) and "Convolutional Networks" (l.541-545). Layer norm normalizes each training
case's summed inputs over the units of a layer, then applies a per-unit gain and bias before the nonlinearity; unlike
batch norm it computes the same thing at training and test time and needs no batch statistics. It is invariant to a
shift added to all of a layer's incoming weight vectors. For I003 it is the primary source of `model.norm: layer`: a
downward shift common to all units of a layer, the kind of step that kills a whole layer, is removed by the
re-centring. Its own evidence for feed-forward networks is one MNIST figure.

## Claims

- **Definition and placement** (Abstract, l.167): "we transpose batch normalization into layer normalization by
  computing the mean and variance used for normalization from all of the summed inputs to the neurons in a layer on a
  {\it single} training case. Like batch normalization, we also give each neuron its own adaptive bias and gain which
  are applied after the normalization but before the non-linearity. Unlike batch normalization, layer normalization
  performs exactly the same computation at training and test times."
- **Why per layer** (Sec. "Layer normalization", l.207-208): "changes in the output of one layer will tend to cause
  highly correlated changes in the summed inputs to the next layer, especially with ReLU units whose outputs can change
  by a lot. This suggests the ``covariate shift'' problem can be reduced by fixing the mean and the variance of the
  summed inputs within each layer."
- **Invariant to a common shift of the incoming weights** (Sec. "Invariance", l.273): "layer normalization is invariant
  to scaling of the entire weight matrix and invariant to a shift to all of the incoming weights in the weight matrix"
  (W' = delta W + 1 gamma^T gives the same output, l.274-276). Table `tab:inv` (l.250-267): batch norm is invariant to
  weight-matrix and weight-vector re-scaling and to dataset re-scaling and re-centring; layer norm to weight-matrix
  re-scaling and re-centring, dataset re-scaling and single-case re-scaling, but not to re-scaling one unit's weight
  vector.
- **Feed-forward result** (Sec. "Permutation invariant MNIST", l.539): "layer normalization is robust to the
  batch-sizes and exhibits a faster training convergence comparing to batch normalization that is applied to all
  layers." Figure only (`fig:mnist`), 784-1000-1000-10 network, Adam, batch 128 and batch 4 (l.531, l.538).
- **Not for ConvNets** (l.544): "layer normalization offers a speedup over the baseline model without normalization, but
  batch normalization outperforms the other methods. With fully connected layers, all the hidden units in a layer tend
  to make similar contributions to the final prediction and re-centering and re-scaling the summed inputs to a layer
  works well."

## Methods and algorithms

Statistics over the H hidden units of a layer for one training case (Eq. `eq:ln`, l.209-214); per-unit gain and bias
after normalization, nonlinearity after that (l.243-245). In the MNIST experiment layer norm is applied to the hidden
layers and not to the logits (l.524).

## Mathematical formulations

\mu^l = \frac{1}{H}\sum_{i=1}^H a^l_i, \quad \sigma^l = \sqrt{\frac{1}{H}\sum_{i=1}^H (a^l_i - \mu^l)^2} (Eq. `eq:ln`, l.209-214);
h_i = f\left(\frac{g_i}{\sigma_i}(a_i - \mu_i) + b_i\right) (l.243-245).

## Architecture

Feed-forward experiment: 784-1000-1000-10 (caption of `fig:mnist`, l.531). Other experiments are recurrent networks
(not read).

## Training protocol and hyperparameters

| Item | Value | Status |
|---|---|---|
| PI-MNIST data | 55,000 training images (l.538) | stated |
| Optimizer | Adam (l.538); its lr and betas not in the text read | stated / unknown |
| Batch size | 128 and 4 (caption, l.531) | stated |
| Seeds | not given | unknown |

## Published results

Feed-forward results are a figure only (`fig:mnist`: negative log likelihood and test error over training); no
numbers in the text. Not on this project's task; no benchmarks file.

## Ambiguities and reproduction notes

1. The evidence for feed-forward networks is one MNIST figure with Adam, without seeds or numbers; the paper's main
   evidence is on recurrent networks.
2. Layer norm re-centres each row across units, so on every row some units are at or above zero before the per-unit
   gain g_i and bias b_i are applied, but one unit can still be negative on every row if its normalized input is
   consistently negative or b_i moves far down (my reading of l.243-245). For I003, where whole layers died, that is
   the relevant property; for a single unit dead on all rows, batch norm (per unit over the batch) is the closer
   constraint (card arxiv:1502.03167).
3. With a per-row statistic over 512 units, a single unit's normalized value is bounded by sqrt(H - 1), about 22.6 for
   H = 512 (my arithmetic, not in the paper).

## Ideas to test

- **`model.norm: layer`** (config only; the project's `Block` normalizes after the linear layer and before the
  activation, the placement of l.167 and l.243-245). Expected effect on I003: a step that lowers all of a layer's
  pre-activations together is cancelled by the re-centring (l.273), so a layer can no longer die as a whole in one
  step; it computes the same thing at training and evaluation, so the project's weight EMAs need no batch statistics
  (unlike `model.norm: batch`). Cost: one per-row mean and variance per layer. Evidence for MLPs: Lyle et al. (card
  arxiv:2402.18762) find layer norm plus L2 most effective, but that MLPs need batch-dimension mean subtraction
  (l.1088 there), so screen both `layer` and `batch`.
- Result in this project (I003, E024, 2026-12-16): `model.norm: layer` prevented the collapse in 6 of 6 seeds (dropout 0.1 and weight decay 4e-2 at depth 5, where 6 of 6 controls collapsed) with no detectable change of val AUC at weight decay 2e-2 (+0.00044, 95% CI -0.00059 to +0.00146), and with shortcuts at depth 8 (E027). Under weight decay 71-84% of the layer-5 gains went to near 0. Technique note `layernorm-between-the-linear-map-and-the-activation-of-each`.

## Citation

```bibtex
@Article{Ba2016LayerN,
 author = {Jimmy Ba and J. Kiros and Geoffrey E. Hinton},
 booktitle = {arXiv.org},
 journal = {ArXiv},
 title = {Layer Normalization},
 volume = {abs/1607.06450},
 year = {2016}
}
```
