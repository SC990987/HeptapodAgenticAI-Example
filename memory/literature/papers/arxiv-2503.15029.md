---
type: paper
id: arxiv:2503.15029
title: 'DRoPE: Directional Rotary Position Embedding for Efficient Agent Interaction
  Modeling'
authors: [Jianbo Zhao, Taiyu Ban, Zhihao Liu, Hangning Zhou, Xiyang Wang, Qibin Zhou,
  Hailong Qin, Mu Yang, Lei Liu, Bin Li]
year: 2025
venue: null
doi: null
url: https://arxiv.org/abs/2503.15029v1
code: null
datasets: [Waymo Open Motion Dataset v1.2]
tags: [rotary-position-embedding, relative-angle, periodicity, attention, motion-forecasting,
  research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v1
categories: [cs.RO, cs.CV]
source_sha256: f0ad7503c1bc3bd955f6b3b3a8d95f015aeaded5c95c350a3fc2f18582ef258b
---

## TL;DR

> Abstract (verbatim): Accurate and efficient modeling of agent interactions is essential for trajectory generation, the core of autonomous driving systems. Existing methods, scene-centric, agent-centric, and query-centric frameworks, each present distinct advantages and drawbacks, creating an impossible triangle among accuracy, computational time, and memory efficiency. To break this limitation, we propose Directional Rotary Position Embedding (DRoPE), a novel adaptation of Rotary Position Embedding (RoPE), originally developed in natural language processing. Unlike traditional relative position embedding (RPE), which introduces significant space complexity, RoPE efficiently encodes relative positions without explicitly increasing complexity but faces inherent limitations in handling angular information due to periodicity. DRoPE overcomes this limitation by introducing a uniform identity scalar into RoPE's 2D rotary transformation, aligning rotation angles with realistic agent headings to naturally encode relative angular information. We theoretically analyze DRoPE's correctness and efficiency, demonstrating its capability to simultaneously optimize trajectory generation accuracy, time complexity, and space complexity. Empirical evaluations compared with various state-of-the-art trajectory generation models, confirm DRoPE's good performance and significantly reduced space complexity, indicating both theoretical soundness and practical effectiveness. The video documentation is available at https://drope-traj.github.io/.

Multi-agent motion generation (Waymo): rotary position embedding (RoPE) cannot encode relative angles correctly,
because its many frequencies break the 2-pi periodicity; DRoPE rotates every 2D sub-block of the query and key by the
agent's heading at a single frequency, so attention depends on the heading difference modulo 2 pi, at the memory
and FLOP cost of plain attention (relative-position encodings by a pair network cost 4-6 times the FLOPs). For HIGGS:
the mechanism for an attention that sees only azimuth differences between objects (the single-frequency RoPE that
card arxiv:2607.18022 used on collider events), and the pitfall to avoid (multi-frequency RoPE on an angle). Read
2026-12-19: Abstract, Secs. Infeasibility of RoPE to handle periodicity, Directional rotary position embedding,
DRoPE-RoPE multi-head attention, Dataset and metrics, Implementation details, Efficiency, Ablation.

## Claims
- **Multi-frequency RoPE breaks angular periodicity.** "RoPE \textbf{cannot operate directly} on the relative
  position (angle) because it embeds this feature implicitly", shown by an example where two pairs with the same
  relative angle get different rotations for every frequency $l \neq 0$ (Sec. Infeasibility of RoPE to handle
  periodicity, l.308-341). *Derived*.
- **Single-frequency rotation encodes the periodic relative angle.** "DRoPE unifies the scalar value across
  dimensions" and Proposition `prop:DRoPE_valid`: $\langle\bar Q_i, \bar K_j\rangle = f(Q_i, K_j, \theta_i - \theta_j
  \bmod 2\pi)$ (Sec. Directional rotary position embedding, l.341-394). *Proved*.
- **Cost.** Against relative-position encodings computed by an MLP per pair: "a 4-6$\times$ increase in FLOPs for RPE
  compared to DRoPE-RoPE across different embedding dimensions", and DRoPE-RoPE "is nearly identical to the
  scene-centric approach" in memory and FLOPs (Sec. Evaluation of space and computational efficiency, l.542-555).
  *Shown* (Fig. `fig:computation_res`).
- **Separate heads for positions and angles.** Head-by-head integration beat intra-head integration and RPE (minADE
  1.3745 against 1.4289 and 1.3910; Table `tab:ablation_study`, Sec. Ablation, l.555-576). *Shown*; no spread or run
  count given; the RPE arm attended to its 50 nearest neighbours only.

## Methods and algorithms
DRoPE: $f^\angle(X, \theta) = \mathrm{BlockDiag}(R(\theta), \dots, R(\theta))X$ applied to queries and keys with the
token's heading; RoPE on positions in other heads (head-by-head) or other sub-vectors (intra-head) (Secs. DRoPE,
DRoPE-RoPE multi-head attention, l.341-459). Polylines normalized in their own frames.

## Mathematical formulations
- Eq. `eq:absolute_angle_emb`: $f^\angle(X,\theta) = \operatorname{BlockDiag}(R(\theta), \dots, R(\theta))X$.
- Proposition `prop:DRoPE_valid`: $\langle\bar{Q}_i, \bar{K}_j\rangle = Q_i^T \operatorname{BlockDiag}(R(\theta_j -
  \theta_i \bmod 2\pi), \dots) K_j$.

## Architecture
Agent and map tokens embedded to 64 dimensions; 3M parameters for the challenge model (Table `tab:cmp`; Sec.
Implementation details, l.525-535).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | Waymo Open Motion Dataset v1.2, 2 Hz, 8 s closed-loop simulation (Sec. Dataset and metrics) | stated |
| optimizer | Adan, lr 1e-2, batch 64, NVIDIA H20 (Sec. Implementation details) | stated |
| schedule, epochs, seeds | not stated in the sections read | unknown |

## Published results
Waymo SimAgents challenge (Table `tab:cmp`): DRoPE-Traj, 3M parameters, minADE 1.2626, REALISM 0.7625 (best minADE in
the table; best REALISM 0.7702 by SMART-tiny-CLSFT, 7M). Validation ablation (Table `tab:ablation_study`): minADE RPE
1.3910, intra-head 1.4289, head-by-head 1.3745. No uncertainties. Not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. No ablation of DRoPE against the same backbone with absolute headings, so the accuracy gain of the relative angular
   encoding itself is not measured here; the claimed benefit is efficiency at query-centric accuracy.
2. Single runs, no spread: the 0.0165 minADE difference between head-by-head and RPE cannot be judged.
3. HIGGS azimuths are scaled (each column spans about ±1.742 for one period, E041 Setup), so the rotation angle is
   $(x - c)\pi/h$ with each column's centre c and half-range h (`higgs.objformer` PHI_RANGES).

## Ideas to test
- **Single-frequency rotary attention on the azimuth (FLAG: makes attention depend on Delta phi).** In E034, rotate
  the query and key sub-blocks of two of the four heads by each object's azimuth (event and class tokens unrotated:
  with no azimuth they would need a convention); combined with removing the absolute azimuths from the token
  features it gives exact rotation invariance, as card arxiv:2607.18022's MPNN+RoPE (+0.0065 AUC over its MPNN at
  475k events, Table `tab:scaling`(a)). Caveat: with RoPE alone the angles enter only the attention weights, not the
  values, so the network cannot form, say, a transverse mass in its value path; canonicalization (card
  arxiv:2110.03336, Ideas) keeps the relative azimuths in the token features and is the simpler first test. Cost:
  about 30 lines; the same time per epoch.

## Citation

```bibtex
@article{Zhao2025Drope,
  title = {DRoPE: Directional Rotary Position Embedding for Efficient Agent Interaction Modeling},
  author = {Jianbo Zhao and Taiyu Ban and Zhihao Liu and Hangning Zhou and Xiyang Wang and Qibin Zhou and Hailong Qin and Mu Yang and Lei Liu and Bin Li},
  year = {2025},
  eprint = {2503.15029},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO}
}
```
