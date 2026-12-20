---
type: paper
id: arxiv:2106.05234
title: Do Transformers Really Perform Bad for Graph Representation?
authors: [Chengxuan Ying, Tianle Cai, Shengjie Luo, Shuxin Zheng, Guolin Ke, Di He,
  Yanming Shen, Tie-Yan Liu]
year: 2021
venue: NeurIPS 2021
doi: null
url: https://arxiv.org/abs/2106.05234v5
code: null
datasets: [PCQM4M-LSC, OGBG-MolPCBA, OGBG-MolHIV, ZINC]
tags: [graph-transformer, attention-bias, pair-features, molecules, research-2026-12-19]
relevance: medium
status: read
ingested: '2026-12-19'
version: v5
categories: [cs.LG, cs.AI]
source_sha256: 0c6e28aa4aaade1efef177ab9fa8c397d7d2b8b3ffcc2fd581adb1deae690bd1
---

## TL;DR

> Abstract (verbatim): The Transformer architecture has become a dominant choice in many domains, such as natural language processing and computer vision. Yet, it has not achieved competitive performance on popular leaderboards of graph-level prediction compared to mainstream GNN variants. Therefore, it remains a mystery how Transformers could perform well for graph representation learning. In this paper, we solve this mystery by presenting Graphormer, which is built upon the standard Transformer architecture, and could attain excellent results on a broad range of graph representation learning tasks, especially on the recent OGB Large-Scale Challenge. Our key insight to utilizing Transformer in the graph is the necessity of effectively encoding the structural information of a graph into the model. To this end, we propose several simple yet effective structural encoding methods to help Graphormer better model graph-structured data. Besides, we mathematically characterize the expressive power of Graphormer and exhibit that with our ways of encoding the structural information of graphs, many popular GNN variants could be covered as the special cases of Graphormer.

Graphormer: a standard transformer over the atoms of a molecule, with the graph structure entered only as learned
attention biases: one learned scalar per shortest-path distance between two nodes (spatial encoding) and an edge
term along the path (edge encoding), plus a degree embedding on the nodes. On 3.8M molecules (PCQM4M-LSC) the
relation and edge biases took the validation MAE of a plain transformer from 0.2276 to 0.1304, and edge features
entered as attention biases beat the same features added to the nodes. It is the generic, non-physics form of the
pair bias that E041 tests with ParT's physics features. Read 2026-12-19: Abstract, Secs. Spatial encoding, Edge
encoding in the attention, Settings and Results (OGB-LSC), Ablation studies; Tables `tab:pcq-table`,
`tab:ablation-table`.

## Claims
- **Pair relations as learned attention biases.** "We assign each (feasible) output value a learnable scalar which will
  serve as a bias term in the self-attention module", $A_{ij} = (h_iW_Q)(h_jW_K)^T/\sqrt d + b_{\phi(v_i,v_j)}$,
  "shared across all layers" (Sec. Spatial encoding, Eq. `eqn:rnpe`, l.1180-1192). *Stated* (method).
- **Relation encodings matter most.** Ablation on PCQM4M-LSC, 12 layers, 100k iterations (Table `tab:ablation-table`):
  no relation encoding 0.2276 validation MAE; Laplacian positional encoding 0.1483; spatial encoding 0.1427; plus
  centrality 0.1396. *Shown*; no spread or run count given.
- **Edge features work better as attention biases than on the nodes.** Same table: edge features via node 0.1328, via
  aggregation 0.1327, via attention bias 0.1304; "our proposed edge encoding performs significantly better, which
  indicates that edge encoding as attention bias is more effective for Transformer to capture spatial information on
  edges" (Sec. Edge encoding, l.1402-1408). *Shown*; "significantly" is not backed by a test in the sections read.
- **Graph transformers without these biases did not scale with width.** GT 0.1400 (0.6M parameters) against GT-Wide
  0.1408 (83.2M): "we do not observe a performance gain along with the growth of parameters of GT" (Sec. Results,
  l.1288-1292; Table `tab:pcq-table`). *Shown*.

## Methods and algorithms
Spatial encoding $b_{\phi(v_i, v_j)}$ indexed by shortest-path distance; edge encoding $c_{ij}$, the mean over the
shortest path of dot products between edge features and learned per-position weights (Eq. `eqn:attn-edge`); centrality
encoding, learned embeddings of in- and out-degree added to node features; a virtual node [VNode] connected to every
node, read for the graph prediction (Sec. Special node).

## Mathematical formulations
- Eq. `eqn:attn-edge`: $A_{ij} = \frac{(h_iW_Q)(h_jW_K)^T}{\sqrt d} + b_{\phi(v_i,v_j)} + c_{ij}$, $c_{ij} =
  \frac1N\sum_{n=1}^N x_{e_n}(w^E_n)^T$.

## Architecture
Graphormer L = 12, d = 768 (47.1M parameters); Graphormer-Small L = 6, d = 512 (12.5M); 32 heads; edge-feature
dimension 32 (Sec. Settings, l.1253-1288; Table `tab:pcq-table`).

## Training protocol and hyperparameters
| item | value | status |
|---|---|---|
| data | PCQM4M-LSC, 3,803,453 graphs (Table `tab:datasets`), the OGB split | stated |
| optimizer | AdamW, eps 1e-8, (beta1, beta2) = (0.99, 0.999) (Sec. Settings) | stated |
| schedule | peak lr 2e-4 (3e-4 for Small), 60k-step warm-up, linear decay, 1M steps, batch 1024, 8 V100 for about 2 days | stated |
| ablations | 12 layers, 100k iterations (Sec. Ablation studies) | stated |
| seeds | not stated for PCQM4M-LSC in the sections read | unknown |

## Published results
PCQM4M-LSC validation MAE (Table `tab:pcq-table`): Graphormer 0.1234 (train 0.0582), Graphormer-Small 0.1264, GIN-VN
0.1395, GT 0.1400, GT-Wide 0.1408. Ablation (Table `tab:ablation-table`): 0.2276 / 0.1483 / 0.1427 / 0.1396 / 0.1328 /
0.1327 / 0.1304 as listed in Claims. Not this project's task; no benchmarks file.

## Ambiguities and reproduction notes
1. In a molecular graph the bonds are not recoverable from the node features, so the biases add information; in
   HIGGS every pair relation is a function of the two tokens' inputs, so a pair bias adds a nonlinear pair function,
   not information. The size of the effect does not transfer.
2. The ablation rows are single runs without spread, at a shortened 100k-iteration schedule.

## Ideas to test
- **Only after E041's screen, and only if its physics pair bias helps:** a generic pair bias from a small network
  on raw pair differences (Delta eta, sin and cos of Delta phi, ratio of the scaled pTs, the two slot ids), in place of
  ParT's physics features, would tell whether the gain needs the physics (FLAG: Delta phi and Delta eta are computed
  physics quantities). Cost: E041's code with another feature function; about E041's time per epoch. If E041 shows
  no gain, this one is not worth running.

## Citation

```bibtex
@article{Ying2021Do,
  title = {Do Transformers Really Perform Bad for Graph Representation?},
  author = {Chengxuan Ying and Tianle Cai and Shengjie Luo and Shuxin Zheng and Guolin Ke and Di He and Yanming Shen and Tie-Yan Liu},
  year = {2021},
  eprint = {2106.05234},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  journal = {NeurIPS 2021}
}
```
