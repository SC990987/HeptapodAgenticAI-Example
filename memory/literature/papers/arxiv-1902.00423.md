---
type: paper
id: arxiv:1902.00423
title: Do We Train on Test Data? Purging CIFAR of Near-Duplicates
authors: [Björn Barz, Joachim Denzler]
year: 2019
venue: Journal of Imaging. 2020; 6(6):41
doi: 10.3390/jimaging6060041
url: https://arxiv.org/abs/1902.00423v2
code: https://cvjena.github.io/cifair/
datasets: [CIFAR-10, CIFAR-100, ciFAIR-10, ciFAIR-100]
tags: [duplicates, train-test-overlap, leakage, memorization, evaluation, benchmark-audit]
relevance: high
status: read
ingested: '2026-12-18'
version: v2
categories: [cs.CV]
source_sha256: 5afdaa184040c09acbc5cf13c6ab078012d000bf66f9cfaef16dc2389443ed4d
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): The CIFAR-10 and CIFAR-100 datasets are two of the most heavily benchmarked datasets in computer vision and are often used to evaluate novel methods and model architectures in the field of deep learning. However, we find that 3.3% and 10% of the images from the test sets of these datasets have duplicates in the training set. These duplicates are easily recognizable by memorization and may, hence, bias the comparison of image recognition techniques regarding their generalization capability. To eliminate this bias, we provide the "fair CIFAR" (ciFAIR) dataset, where we replaced all duplicates in the test sets with new images sampled from the same domain. We then re-evaluate the classification performance of various popular state-of-the-art CNN architectures on these new test sets to investigate whether recent research has overfitted to memorizing data instead of learning abstract concepts. We find a significant drop in classification accuracy of between 9% and 14% relative to the original performance on the duplicate-free test set. The ciFAIR dataset and pre-trained models are available at https://cvjena.github.io/cifair/, where we also maintain a leaderboard.

Summary: an audit of a standard image benchmark for test images that duplicate training images (exact,
near-duplicate, very similar; found by nearest neighbours in a CNN feature space and checked by hand). The
duplicated test images are classified almost perfectly by memorization; replacing them (ciFAIR) raises every
model's error and leaves the ranking of six architectures nearly unchanged. For I007 it is the closest published
analogue of a deduplicated evaluation split and of the "twin subset reads much better" measurement.

## Claims

- **Overlap measured** (Sec. Duplicate Statistics, l.263-327): "We found 891 duplicates from the CIFAR-100 test set in
  the training set and 104 duplicates within the test set itself. In total, 10\% of the test images have duplicates.
  The situation is slightly better for CIFAR-10, where we found 286 duplicates in the training and 39 in the test set,
  amounting to 3.25\% of the test set." *Shown* (manual annotation of nearest-neighbour pairs).
- **Duplicated test images are read by memorization** (same section): "On the subset of test images with duplicates in
  the training set, the ResNet-110 [...] models [...] achieve error rates of 0\% and 2.9\% on CIFAR-10 and CIFAR-100,
  respectively. These are in stark contrast to the 5.3\% and 26.1\% obtained by this model on the full test set,
  verifying that even near-duplicate and highly similar images can be classified far too easily by memorization."
  *Shown* for one architecture.
- **Why it matters for selection** (Introduction, l.154-189): "With a growing number of duplicates, however, we run the
  risk of comparing them in terms of their capability of memorizing the training data, which increases with model
  capacity." and "The significance of these performance differences hence depends on the overlap between test and
  training data." *Argued*, not measured.
- **Effect of the fix** (Sec. Re-evaluation of the State of the Art, l.354-396, Table `tbl:performance`): "On average,
  the error rate increases by 0.41 percent points on CIFAR-10 and by 2.73 percent points on CIFAR-100. [...] The
  ranking of architectures is stable on CIFAR-100, and only WRN and DenseNet swapped positions on CIFAR-10." *Shown*.
- **Conclusion on capacity** (Sec. Conclusions, l.396-426): "all models we tested have sufficient capacity to memorize
  the complete training data. In the past, the high fraction of near-duplicates in the test data might hence have
  prevented the publication of less over-parameterized approaches that are computationally more efficient and might
  generalize just as well as other models, but fail to memorize the duplicates." *Speculation*.

## Methods and algorithms

Train a small CNN on the training set, take L2-normalized global-pooling features, find each test image's nearest
training image, inspect pairs by hand in order of distance and label them exact duplicate, near-duplicate, very
similar or different (Secs. Mining Duplicate Candidates, l.207-226; Manual Annotation, l.226-263). Every duplicate test
image is then replaced by a new Tiny Images picture that is not a duplicate of its three nearest neighbours in the
training and test sets (Sec. The Duplicate-Free ciFAIR Test Dataset, l.327-354). Training sets are unchanged.

## Mathematical formulations

None beyond error rates; "Gap" is the absolute difference in error, "Rel. Gap" the gap relative to the original error
(Sec. Re-evaluation, l.354-396).

## Architecture

Six CNNs (Plain-11, ResNet-110, WRN-28-10, DenseNet-BC L=190 k=40, ResNeXt-29 8x64d, PyramidNet-272-200), trained by
the authors (Table `tbl:performance`).

## Training protocol and hyperparameters

- Data and splits (stated): original CIFAR training sets (50,000 images); test sets of 10,000 images, original and
  ciFAIR (Secs. The CIFAR Datasets, The Duplicate-Free ciFAIR Test Dataset).
- Recipes (stated, Sec. Re-evaluation): "we used the original source code, where it has been provided by the authors,
  and followed their instructions for training (i.e., learning rate schedules, optimizer, regularization etc.)".
- Number of runs (unknown): no standard deviations are reported; inferred one run per architecture.
- Model selection, stopping rule (unknown).

## Published results

Table `tbl:performance` (l.357), test error, one run per model (inferred), CIFAR -> ciFAIR (gap; relative gap):

| Model | CIFAR-10 | ciFAIR-10 | Gap | Rel. | CIFAR-100 | ciFAIR-100 | Gap | Rel. |
|---|---|---|---|---|---|---|---|---|
| Plain-11 | 5.91% | 6.43% | 0.52 | 8.80% | 27.82% | 31.34% | 3.52 | 12.65% |
| ResNet-110 | 5.26% | 5.77% | 0.51 | 9.70% | 26.05% | 29.24% | 3.19 | 12.25% |
| WRN-28-10 | 3.89% | 4.25% | 0.36 | 9.25% | 18.95% | 21.48% | 2.53 | 13.35% |
| DenseNet-BC | 3.90% | 4.20% | 0.30 | 7.69% | 18.62% | 21.02% | 2.40 | 12.89% |
| ResNeXt-29 | 3.56% | 3.95% | 0.39 | 10.96% | 18.38% | 20.84% | 2.46 | 13.38% |
| PyramidNet | 3.58% | 4.00% | 0.42 | 11.73% | 17.05% | 19.38% | 2.33 | 13.67% |

Not HIGGS, not tabular; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes

1. The relative gap is stated as "can be up to 12\%" in the text (Sec. Re-evaluation) and "between 9\% and 14\%" in the
   abstract, while the table runs from 7.69% (DenseNet, CIFAR-10) to 13.67% (PyramidNet, CIFAR-100). The table is the
   number to use; the abstract's "drop in classification accuracy [...] relative to the original performance" is a
   relative increase of the error rate.
2. ciFAIR replaces duplicates with new images; the gap therefore also contains any difference between the new images
   and the ones they replaced (the authors screened them for duplicates and followed the labeling instructions, Sec.
   The Duplicate-Free ciFAIR Test Dataset). For HIGGS no new events from the same generator exist, so the analogue is
   removal of the duplicated rows (as Laroca et al. did for AOLP-Fair-B, card arxiv:2304.04653).
3. Near-duplicates in images (shifts, colour changes) are a broader class than HIGGS's byte-identical rows; the
   memorization reading of exact copies is the cleaner case.

## Ideas to test

- **I007, deduplicated evaluation (2026-12-18).** Report every validation AUC on the rows without a training twin next
  to all rows (`auc_nodup`), and at the registered test look report test AUC on the test rows without a training twin
  as well. Expected: the ranking of the project's models is unchanged (as here and in I007 section d), absolute
  numbers lower by the twins' share times the memorization gap. Cost: an index of twin rows, no training.

## Citation

```bibtex
@Article{Barz2019DoWT,
 author = {Björn Barz and Joachim Denzler},
 booktitle = {Journal of Imaging},
 journal = {Journal of Imaging},
 title = {Do We Train on Test Data? Purging CIFAR of Near-Duplicates},
 volume = {6},
 year = {2019}
}
```
