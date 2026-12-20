---
type: paper
id: arxiv:1610.00790
title: Adaptive Neuron Apoptosis for Accelerating Deep Learning on Large Scale Systems
authors: [Charles Siegel, Jeff Daily, Abhinav Vishnu]
year: 2016
venue: 2016 IEEE International Conference on Big Data (Big Data)
doi: 10.1109/BigData.2016.7840668
url: https://arxiv.org/abs/1610.00790v1
code: null
datasets: [HIGGS (UCI)]
tags: [hep, higgs, pruning, unverified-claim]
relevance: low
status: read
ingested: '2026-12-13'
version: v1
categories: [cs.NE]
source_sha256: 631aea0d1c98d95f023d521abe3cca581d96e0af5d0ba6e9cba8e0a54096e059
bibtex_source: manual
---

## TL;DR

> Abstract (verbatim): We present novel techniques to accelerate the convergence of Deep Learning algorithms by conducting low overhead removal of redundant neurons -- apoptosis of neurons -- which do not contribute to model learning, during the training phase itself. We provide in-depth theoretical underpinnings of our heuristics (bounding accuracy loss and handling apoptosis of several neuron types), and present the methods to conduct adaptive neuron apoptosis. Specifically, we are able to improve the training time for several datasets by 2-3x, while reducing the number of parameters by up to 30x (4-5x on average) on datasets such as ImageNet classification. For the Higgs Boson dataset, our implementation improves the accuracy (measured by Area Under Curve (AUC)) for classification from 0.88/1 to 0.94/1, while reducing the number of parameters by 3x in comparison to existing literature. The proposed methods achieve a 2.44x speedup in comparison to the default (no apoptosis) algorithm.

Neuron pruning during training ("apoptosis") in an MPI version of Caffe. The paper claims a HIGGS AUC of 0.94
with a 4x512 network pre-trained layer by layer as autoencoders, "6 percentage points" above a 0.88 baseline that
it attributes to Sadowski et al. No split, run count, table or figure value supports the 0.94, and the cited
baseline paper is a NIPS 2014 paper on Higgs boson decay modes, not the UCI HIGGS paper. For this project it is an
unverified claim, not a result comparable with 0.893; it is recorded so that it is recognised if it resurfaces.

## Claims
- **AUC 0.94 on HIGGS (stated, not shown).** "Using deeper networks, our AUC is 0.94/1 -- which is 6 percentage
  points better than previously published result" (Sec. Performance Evaluation, "Science Results with Neuron
  Apoptosis", source.tex l.865-867; also Abstract and Contributions l.207-211). No table or figure reports the
  value; the text gives no split, number of runs or checkpoint.
- **The model behind it.** "We used a deeper network than ever considered before with Higgs by using a
  512x512x512x512 network. Being a 4 layer network, we used autoencoders for learning weights layer by layer,
  conducted training on the output layer and compared the results for apoptosis and the default algorithm."
  (same subsection, l.858-863).
- **Baseline attribution.** "The peak AUC reported by Sadowski et al. is 0.88/1." (l.855), citing
  `sadowski:nips14` = "Searching for higgs boson decay modes with deep learning", NIPS 27 (2014)
  (`source/arxiv_version.bbl` l.55-60); the section describes that work as "a three layer DNN (500x500x500)
  network with neuron dropout" (l.826-829).
- **Speed claim.** With a 512x512x512 network and aggressive apoptosis, "a speedup of 6x -- while no reduction in
  Area Under Curve (AUC)" on up to 540 cores (Sec. Higgs Boson Particle Classification, l.839-842; Fig.
  `fig:higgs_speedup`).

## Methods and algorithms
Removal of neurons whose incoming or outgoing synapses contribute little, at points during training chosen by
several heuristics (Sec. Neuron Apoptosis Solution Space), implemented in Caffe with MPI data parallelism.

## Mathematical formulations
Not needed: the pruning bounds (Sec. Proofs on Error Bounds) do not bear on the HIGGS number.

## Architecture
HIGGS: 512x512x512 (speed test) and 512x512x512x512 (the 0.94 claim); activation not stated in the HIGGS section.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | "Higgs Boson classification dataset (11M samples)" (Sec. Datasets, l.772-773) | stated |
| split, test rows | not given | unknown |
| metric | AUC (l.832-835) | stated |
| preprocessing, features | not given | unknown |
| pre-training | layer-wise autoencoders for the 4x512 network (l.861-862) | stated |
| "conducted training on the output layer" | whether the hidden layers were fine-tuned afterwards | unknown (wording ambiguous) |
| optimizer, learning rate, batch, epochs, stopping | not given | unknown |
| runs, seeds | not given | unknown |
| software, hardware | Caffe modified for MPI, cuDNN v3, CUDA 7.0; 27 nodes with Xeon E5-2680 v2, six with Tesla K40m (Sec. Hardware and Software Details, l.755-768) | stated |

## Published results
- HIGGS AUC "0.94/1" for 512x512x512x512 with apoptosis (text only: Abstract; l.207-211; l.866); baseline "0.88/1"
  attributed to Sadowski et al. (l.855). No spread, run count, split or table.
- Not added to `benchmarks/`: no protocol to compare against.

## Ambiguities and reproduction notes
1. **Dataset and citation do not match.** The dataset is described as the 11M-event HIGGS set (l.772-773), but the
   baseline and the 500x500x500 dropout network are attributed to a NIPS 2014 paper titled "Searching for higgs boson
   decay modes with deep learning" (bibliography), not to the UCI HIGGS paper arXiv:1402.4735. Neither 0.88 nor 0.94
   matches a number in arXiv:1402.4735 (0.885 Table 1; 0.893 Suppl. Table 3). The NIPS paper has no card here.
2. **No held-out set is defined.** An AUC of 0.94 is about 0.05 above every other full-HIGGS result found in the
   2026-12-13 search (highest credible values 0.885-0.893); evaluation on training data, on another dataset or on a
   different metric would each explain it. Unresolved: no code, no table.
3. The abstract calls AUC "the accuracy (measured by Area Under Curve (AUC))", mixing the two metrics.

## Ideas to test
None. The claim cannot be reproduced from the text and should not guide experiments; if a source quotes "AUC 0.94
on HIGGS", it traces to this unsupported statement.

## Citation

```bibtex
@inproceedings{Siegel2016Adaptive,
  title = {Adaptive Neuron Apoptosis for Accelerating Deep Learning on Large Scale Systems},
  author = {Charles Siegel and Jeff Daily and Abhinav Vishnu},
  booktitle = {2016 IEEE International Conference on Big Data (Big Data)},
  pages = {753--762},
  year = {2016},
  doi = {10.1109/BigData.2016.7840668},
  eprint = {1610.00790},
  archivePrefix = {arXiv},
  primaryClass = {cs.NE}
}
```

Entry written by hand on 2026-12-20 (reference check of E047's report): the paper appeared in the 2016 IEEE
International Conference on Big Data, pp. 753-762, doi 10.1109/BigData.2016.7840668 (Crossref record checked on
2026-12-20: same title, authors and year); arXiv gives no journal reference, and Semantic Scholar was rate-limited. Line
numbers on this card refer to arXiv v1, not the IEEE text.
