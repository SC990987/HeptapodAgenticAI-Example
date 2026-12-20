---
type: paper
id: arxiv:1712.00409
title: Deep Learning Scaling is Predictable, Empirically
authors: [Joel Hestness, Sharan Narang, Newsha Ardalani, Gregory Diamos, Heewoo Jun,
  Hassan Kianinejad, Md. Mostofa Ali Patwary, Yang Yang, Yanqi Zhou]
year: 2017
venue: null
doi: null
url: https://arxiv.org/abs/1712.00409v1
code: null
datasets: [machine-translation, language-modeling, image-classification-1000-class, speech-recognition]
tags: [scaling-laws, learning-curves, irreducible-error, ceiling]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.LG, stat.ML]
source_sha256: 44b1e11ab02be8616312eaadf5a9d100a425ca7d14315704e4ec802f698ff08c
---

## TL;DR


> Abstract (verbatim): Deep learning (DL) creates impactful advances following a virtuous recipe: model architecture search, creating large training data sets, and scaling computation. It is widely believed that growing training sets and models should improve accuracy and result in better products. As DL application domains grow, we would like a deeper understanding of the relationships between training set size, computational scale, and model accuracy improvements to advance the state-of-the-art. This paper presents a large scale empirical characterization of generalization error and model size growth as training sets grow. We introduce a methodology for this measurement and test four machine learning domains: machine translation, language modeling, image processing, and speech recognition. Our empirical results show power-law generalization error scaling across a breadth of factors, resulting in power-law exponents---the "steepness" of the learning curve---yet to be explained by theoretical work. Further, model improvements only shift the error but do not appear to affect the power-law exponent. We also show that model size scales sublinearly with data size. These scaling relationships have significant implications on deep learning research, practice, and systems. They can assist model debugging, setting accuracy targets, and decisions about data set growth. They can also guide computing system design and underscore the importance of continued computational scaling.

Summary: Learning curves (generalization error against training-set size) follow power laws across four deep-learning
domains; better architectures shift the curve down but do not change its exponent. The authors sketch three regions
(small data, power law, irreducible error) and state that their applications had not reached the irreducible region.
For HIGGS the measurement method (shards spanning 2-3 orders of magnitude in 2x steps, one fixed validation set) is the
template for a cheap headroom estimate.

## Claims
- **Power laws; architecture moves the intercept, not the exponent** (Introduction, l.107): "Improved model
  architectures and optimizers can improve the power-law intercept, but not the exponent; models for a single domain
  show the same learning curve steepness." *Shown* across the four domains.
- **Three regions** (Introduction, l.107): "With sufficiently large training sets, models will saturate in a region
  dominated by irreducible error (e.g., Bayes error)." *Asserted* for real applications; see next.
- **Not reached** (Sec. The Learning Curves of Real Applications, l.444): "Although we have yet to reach the irreducible
  error region for real applications in this study, we have tested that this lower bound exists for toy problems."
- **Example exponents** (Sec. Image Classification, l.320): "The top-1 classification error exponent is $\beta_g =
  -0.309$. On the other hand, the exponent for top-5 classification error is $\beta_g = -0.488$." *Shown*.
- **Beyond irreducible error** (Sec. Operational Implications, l.496): "To improve error beyond this irreducible level
  may require techniques that could increase the information content of the data to distinguish between the samples
  that contribute to the Bayes error." *Stated*.

## Methods and algorithms
Shards of a shuffled training set spanning 2-3 orders of magnitude "in steps of roughly 2$\times$" with one
validation set disjoint from all shards (Sec. Measuring Model Accuracy..., l.185); model size re-searched per shard
(l.189-195).

## Mathematical formulations
$\varepsilon(m) \propto m^{\beta_g}$ in the power-law region (exponents per domain in Secs. 4.1-4.4).

## Architecture
Domain SOTA models with reduced hyperparameters; not relevant here.

## Training protocol and hyperparameters
Regularization removed while sizing models; best-fit model per shard by grid search (l.189-195). *Stated*.

## Published results
Exponents per domain in the text and figures; only the image-classification exponents above are copied.

## Ambiguities and reproduction notes
1. No domain reached the irreducible region (l.444), so the paper gives no worked asymptote estimate.
2. The model size is re-tuned per shard for the main, composite learning curves (l.189-195, l.240); a fixed recipe
   across shards measures a different curve. The paper's own fixed-size models (Sec. Neural Machine Translation) follow
   a power law plus a constant, "learning curves for a single model family can be closely represented by a power-law +
   constant" (l.236), as prior work predicts for a model that "runs out of capacity on larger data sets", with gamma
   "the error when the model family has exhausted its capacity" (l.234); their exponents were -0.360 and -0.300 (l.236)
   against about -0.128 for the composite curve (l.240), and with more data "optimization becomes more difficult and
   models run out of capacity" (l.242). Added 2026-12-20 (reference check of E047's report).

## Ideas to test
- **HIGGS learning curve as headroom measurement.** Train the E035 recipe on nested train subsets of 1/64 to 1 of the
  10M rows in 2x steps, read the same validation set, and fit power law plus constant to 1 - AUC (or to validation
  log loss). A curve still straight on log-log at 10M rows says data is the bottleneck and the asymptote is not
  identifiable; a bent curve gives this family's limit, which is an upper estimate for this recipe, not the Bayes
  limit.

  Done as E047 (2026-12-20; validation rows without a training twin): E035's MLP on 312,500 to 10M rows and E034's
  transformer on 1.25M to 10M, the decay scaled with the rows. The MLP's curve is still straight in log-log at 10M
  (local exponent 0.12-0.13 over the last three doublings), so its asymptote is not identified; the transformer's bends,
  and its fit levels off at 0.914 (0.911 to 0.921) at its fixed size, a figure that rests on one seed per size below
  10M, which is this recipe's limit under more rows, not the Bayes limit (E047, Analysis). This paper re-searched the
  model size per shard (Ambiguities 2); E047 did not.

## Citation

```bibtex
@article{Hestness2017Deep,
  title = {Deep Learning Scaling is Predictable, Empirically},
  author = {Joel Hestness and Sharan Narang and Newsha Ardalani and Gregory Diamos and Heewoo Jun and Hassan Kianinejad and Md. Mostofa Ali Patwary and Yang Yang and Yanqi Zhou},
  year = {2017},
  eprint = {1712.00409},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
