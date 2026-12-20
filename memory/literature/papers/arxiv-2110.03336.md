---
type: paper
id: arxiv:2110.03336
title: Frame Averaging for Invariant and Equivariant Network Design
authors: [Omri Puny, Matan Atzmon, Heli Ben-Hamu, Ishan Misra, Aditya Grover, Edward
    J. Smith, Yaron Lipman]
year: 2021
venue: International Conference on Learning Representations (Semantic Scholar record)
doi: null
url: https://arxiv.org/abs/2110.03336v4
code: null
datasets: [ABC CAD normal estimation, n-body, graph separation]
tags: [equivariance, frame-averaging, canonicalization, invariance, point-cloud, research-2026-12-19]
relevance: high
status: read
ingested: '2026-12-19'
version: v4
categories: [cs.LG, stat.ML]
source_sha256: ed6b768e8fd91fafc0736718ec71cbcb779e599240f2cfdef042a362827d88a2
bibtex_source: s2
---

## TL;DR

> Abstract (verbatim): Many machine learning tasks involve learning functions that are known to be invariant or equivariant to certain symmetries of the input data. However, it is often challenging to design neural network architectures that respect these symmetries while being expressive and computationally efficient. For example, Euclidean motion invariant/equivariant graph or point cloud neural networks. We introduce Frame Averaging (FA), a general purpose and systematic framework for adapting known (backbone) architectures to become invariant or equivariant to new symmetry types. Our framework builds on the well known group averaging operator that guarantees invariance or equivariance but is intractable. In contrast, we observe that for many important classes of symmetries, this operator can be replaced with an averaging operator over a small subset of the group elements, called a frame. We show that averaging over a frame guarantees exact invariance or equivariance while often being much simpler to compute than averaging over the entire group. Furthermore, we prove that FA-based models have maximal expressive power in a broad setting and in general preserve the expressive power of their backbone architectures. Using frame averaging, we propose a new class of universal Graph Neural Networks (GNNs), universal Euclidean motion invariant point cloud networks, and Euclidean motion invariant Message Passing (MP) GNNs. We demonstrate the practical effectiveness of FA on several applications including point cloud normal estimation, beyond $2$-WL graph separation, and $n$-body dynamics prediction, achieving state-of-the-art results in all of these benchmarks.

Exact invariance for any backbone by averaging it over a small, input-dependent set of group elements (a frame)
instead of the whole group; a frame of one element is a canonicalization. On normal estimation from point clouds,
training a DGCNN on randomly rotated data (augmentation) left its error 1.6-1.8 times that of the frame-averaged DGCNN at
every data size tried (10k to 100k CAD models). For HIGGS: the recipe for exact invariance under the azimuthal rotation
(a frame of one element, the lepton's azimuth) and the two reflections (average over their four combinations),
against E017/E021's augmentation and E033's test-time averaging. Read 2026-12-19: Abstract, Sec. Frame averaging for
function symmetrization, Approximation of invariant FA, Point clouds Euclidean motions (frame), Point clouds normal
estimation (Table `tab:normal`), App. training details.

## Claims
- **Averaging over an equivariant frame gives exact invariance.** Theorem `thm:frame`: "Let $\gF$ be a $G$
  equivariant frame [...] Then, $\ip{\phi}_\gF$ is $G$ invariant" with $\ip{\phi}_\gF(X) = \frac{1}{|\gF(X)|}
  \sum_{g\in\gF(X)} \phi(\rho_1(g)^{-1}X)$ (Eq. `e:inv`, Sec. Frame averaging for function symmetrization,
  l.743-793). *Proved* (App. Proof of Theorem thm:frame).
- **Small frames instead of the group.** "averaging over a frame guarantees exact invariance or equivariance while
  often being much simpler to compute than averaging over the entire group" (Abstract). The one-element example: for
  translations, $\ip{\phi}_\gF(\vx) = \phi(\vx - \frac1n(\one^T\vx)\one)$ (l.743-793), a canonicalization. *Stated*.
- **Expressivity preserved.** "we prove that FA-based models have maximal expressive power in a broad setting and in
  general preserve the expressive power of their backbone architectures" (Abstract). *Proved* (Theorem
  `thm:maximally_expressive`).
- **Frame averaging beats training on rotated copies.** Table `tab:normal` (Sec. Point clouds: normal estimation):
  DGCNN trained and tested on randomly rotated data (SO(3)/SO(3)) 0.121 ± 0.001, 0.122 ± 0.001 and 0.112 ± 0.001 at
  10k, 50k and 100k models, against FA-DGCNN 0.071 ± 0.003, 0.068 ± 0.004 and 0.071 ± 0.009; DGCNN on the original
  orientations (I/I) 0.070, 0.061, 0.058. *Shown*; the number of runs behind the ± is not stated in the sections read.
- **Random frame samples are a good approximation.** Eq. `e:FA_approx` averages over k uniform samples from the frame;
  "approximate FA is more invariant even with as little as $k=1$ samples" than group averaging (Sec. Graphs:
  expressive power, l.1285). *Shown* on graph separation.

## Methods and algorithms
Frame averaging (FA): choose a G-equivariant set-valued map $\gF(X) \subset G$, average the backbone over
$\rho_1(g)^{-1}X$ for $g \in \gF(X)$. For E(d) on point clouds the frame is built by PCA: centroid, eigenvectors of the
covariance, and all sign choices $\alpha_i \in \{-1, 1\}$, $2^d$ elements (4 in 2D, 8 in 3D), halved for SE(d) (Sec.
Point clouds, Euclidean motions, l.890-932). Defined where the covariance has a simple spectrum; near repeated
eigenvalues "small perturbation can lead to large frame change" (same section). FA-PointNet, FA-DGCNN, FA-GIN+ID,
FA-MLP and FA-GNN are the backbones frame-averaged.

## Mathematical formulations
- Invariant FA (Eq. `e:inv`): $\ip{\phi}_\gF(X) = \frac{1}{|\gF(X)|}\sum_{g\in \gF(X)} \phi(\rho_1(g)^{-1}X)$.
- Frame equivariance (Def. `def:frame`): $\gF(\rho_1(g)X) = g\gF(X)$.
- Sampled FA (Eq. `e:FA_approx`): $\frac1k\sum_{i=1}^k \phi(\rho_1(g_i)^{-1}X)$, $g_i$ uniform in $\gF(X)$.

## Architecture
Backbones PointNet and DGCNN (normal estimation), GIN+ID and an MLP (graph separation), a message-passing GNN
(n-body); details in App. Implementation details. Not read beyond the normal-estimation training details.

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| normal estimation data | ABC CAD collections of 10k, 50k and 100k models, the benchmark's random train/test splits (Sec. Point clouds: normal estimation) | stated |
| metric | $1 - (\vn^T\hat\vn)^2$, lower is better | stated |
| settings | I/I, I/SO(3) (train original, test rotated), SO(3)/SO(3) (train and test rotated) | stated |
| optimizer | Adam, fixed lr 1e-3, batch 32 (PointNet) or 16 (DGCNN), 250 epochs, one V100 (App. Training details, l.1761-1767) | stated |
| runs per entry | not stated in the sections read | unknown |

## Published results
Table `tab:normal` (normal-estimation error, mean ± spread, number of runs not stated), SO(3)/SO(3) at 10k / 50k /
100k: PointNet 0.258 / 0.232 / 0.231; VN-PointNet 0.223 / 0.187 / 0.185; FA-PointNet 0.161 / 0.150 / 0.149; DGCNN 0.121
/ 0.122 / 0.112; VN-DGCNN 0.144 / 0.127 / 0.127; FA-DGCNN 0.071 / 0.068 / 0.071. Not this project's task; no benchmarks
file.

## Ambiguities and reproduction notes
1. The SO(3)/SO(3) baseline is augmentation at test time as well (test inputs are rotated), so the comparison is
   with an augmented model scored on rotated inputs, not with an augmented model averaged over rotations at test
   time; the latter (E033's design) is not in the table.
2. The number of runs behind the ± values is not stated in the sections read.
3. A frame defined by a sign or an ordering is discontinuous where the defining quantity is degenerate (the paper's
   PCA frame near repeated eigenvalues). For HIGGS: the lepton's azimuth defines a one-element rotation frame that is
   continuous everywhere (the lepton is always present and its azimuth always defined); a sign convention for the
   reflections (say, the lepton's pseudorapidity made positive) would be discontinuous at zero, where the lepton's
   pseudorapidity is densest, so averaging over the four reflections is the continuous choice (our reasoning, not the
   paper's).

## Ideas to test
- **Canonical azimuth plus reflection frame averaging in E034 (FLAG: computes Delta phi).** Inside the network,
  replace each object's azimuth by its difference from the lepton's (wrapped to one period; the lepton's own azimuth
  dropped), and average the network over the four combinations of the two reflections (all azimuths negated, all
  pseudorapidities negated) at evaluation; in training, one random reflection per row and step (the sampled FA of Eq.
  `e:FA_approx` with k = 1). The network is then exactly invariant under every azimuthal rotation, not only the
  rotation by pi that E033 averages over. Cost: about 30-40 lines in `higgs.objformer`, the same time per epoch;
  evaluation 4 forward passes. Expected: unknown on HIGGS; this table shows FA ahead of augmentation at all data sizes
  tried, and E033's rotation by pi alone gave E028 +0.00059.

## Citation

```bibtex
@Article{Puny2021FrameAF,
 author = {Omri Puny and Matan Atzmon and Heli Ben-Hamu and Ishan Misra and Aditya Grover and Edward James Smith and Y. Lipman},
 booktitle = {International Conference on Learning Representations},
 journal = {ArXiv},
 title = {Frame Averaging for Invariant and Equivariant Network Design},
 volume = {abs/2110.03336},
 year = {2021}
}
```
