---
type: paper
id: arxiv:2011.04106
title: Ensemble Knowledge Distillation for CTR Prediction
authors: [Jieming Zhu, Jinyang Liu, Weiqi Li, Jincai Lai, Xiuqiang He, Liang Chen,
  Zibin Zheng]
year: 2020
venue: CIKM 2020
doi: null
url: https://arxiv.org/abs/2011.04106v2
code: null
datasets: [Criteo (46M), Avazu (40M), Huawei production (231M)]
tags: [ctr, recommender, distillation, ensembles, auc, student-beats-teacher]
relevance: medium
status: read
ingested: '2026-12-19'
version: v2
categories: [cs.LG, cs.IR]
source_sha256: c4ce472d2c17999f415ebba5b3873e8338e47a8260211c80058b8d03d2d6d1cb
bibtex_source: s2
---

## TL;DR


> Abstract (verbatim): Recently, deep learning-based models have been widely studied for click-through rate (CTR) prediction and lead to improved prediction accuracy in many industrial applications. However, current research focuses primarily on building complex network architectures to better capture sophisticated feature interactions and dynamic user behaviors. The increased model complexity may slow down online inference and hinder its adoption in real-time applications. Instead, our work targets at a new model training strategy based on knowledge distillation (KD). KD is a teacher-student learning framework to transfer knowledge learned from a teacher model to a student model. The KD strategy not only allows us to simplify the student model as a vanilla DNN model but also achieves significant accuracy improvements over the state-of-the-art teacher models. The benefits thus motivate us to further explore the use of a powerful ensemble of teachers for more accurate student model training. We also propose some novel techniques to facilitate ensembled CTR prediction, including teacher gating and early stopping by distillation loss. We conduct comprehensive experiments against 12 existing models and across three industrial datasets. Both offline and online A/B testing results show the effectiveness of our KD-based training strategy.

Summary: Huawei's CTR group distils one teacher or an ensemble of teachers (DeepFM + DCN + xDeepFM, "3T") into a plain
DNN student with soft labels after teacher pre-training. The students are reported to beat their teachers, and the
3T-distilled DNN to beat the best baseline by 3.2-10.5 per mille AUC. The students, however, train on the training rows
plus the validation rows (early stopping on the distillation loss instead of on validation), and the results tables are
images whose per-cell numbers could not be read here. For HIGGS this is the CTR counterpart of E032; it suggests a
student trained on more rows than its teacher, which is not available here (the validation rows drive selection), and
it reports that teachers from different data partitions made better ensembles than teachers from different
architectures, against this project's evidence (transformer-MLP correlation 0.972-0.977 against 0.986 between MLP
seeds).

## Claims
- **Students beat teachers** (Sec. Performance across Different Teachers and Students, l.576): "All student models
  trained with KD achieve even better performance than those using teachers only." *Shown* in Table `sec4-3` (an
  image; values not read).
- **Ensemble teachers help most** (same section, l.578): "3T$\rightarrow$DNN makes up to $12.5$\textperthousand~and
  $5$\textperthousand~absolute improvements in AUC over a single teacher model for Avazu and Criteo, respectively."
  *Stated* in the text.
- **Against the state of the art** (Sec. Comparison with the State-of-the-art Models, l.615): "3T makes
  $10.5$\textperthousand~, $3.7$\textperthousand~, and $3.2$\textperthousand~absolute improvements in AUC over the
  best-performing baseline models for the three datasets." The caption of Table `tab: compare_sota` adds "indicates
  $p<0.001$ by two tailed paired t-test with 5 runs". *Stated*; table values not read.
- **More teachers help, with diminishing returns; data-partition teachers beat architecture teachers** (Sec.
  Performance of Different Teacher Ensembles, l.585): "applying more teachers (1T$\rightarrow$3T$\rightarrow$6T) for
  ensemble distillation results in higher performance of student models. But the increase diminishes. In addition,
  teacher ensembles trained on different data partitions perform better (i.e., D better than M)", qualified by "This is
  partly due to the reason that we use the best-performing single teachers for 3T(D) and 6T(D) settings." *Shown* in an
  image table; confounded as the authors say.
- **Ensembles win competitions** (Sec. Distillation from Multiple Teachers, l.360): "Model ensemble is a powerful
  technique to improve prediction accuracy and has become a dominant solution to win various recommendation
  competitions (e.g., Kaggle, Netflix)". *Stated*, citations only.

## Methods and algorithms
Soft-label KD (BCE to the label plus a tempered term to the teacher's output, weights beta + gamma = 1) or hint
regression; teacher pre-training then student training ("pre-train") or joint ("co-train"); for several teachers a
sample-wise softmax gating network over the teachers' logits (Eq. `equ:adaptive_KD_loss` and the gating equation,
l.370-385); student early stopping on the distillation loss (Sec. Early stopping via distillation loss, l.433-440).

## Mathematical formulations
L_KD(S, T) = L_KD(S, sum_i alpha_i T_i), with alpha_i = softmax_i(w_i z_{T_i} + b_i) (l.370-385).

## Architecture
Student DNN 500 x 5 in the KD-scheme comparison (Sec. Performance of Different KD Schemes, l.551); grid over 2-6 layers
of 300-600 units otherwise (Sec. Implementation details, l.531-540). *Stated*.

## Training protocol and hyperparameters
- Data: Criteo, last two days split equally into validation and test, rest training; Avazu random 8:1:1; production 7
  days training, last day split into validation and test (Sec. Datasets, l.483-493). *Stated*.
- Student training uses the validation rows as training data: "This eliminates the need to retain the validation set
  and helps the student model generalize better by using the validation set (often the most recent data) to enrich the
  training data." (Sec. Early stopping via distillation loss, l.437). *Stated*.
- Adam, batch 2000, lr 1e-3; L2 on embeddings 0-1e-5; dropout 0.1-0.5; temperature 1-15; KD weight beta 0-1 in steps of
  0.1; early stopping after 3 epochs without improvement (Sec. Implementation details, l.531-540). *Stated*.
- Runs: 5 per model for the significance test (caption of Table `tab: compare_sota`). *Stated*.

## Published results
Only the text values above are read; Tables `sec4-2`, `sec4-3`, `sec4-4`, `tab: compare_sota` and `sec4-7-1` are
included as PDF images (`fig/Sec4-*.pdf`) and their cells were not read. Which dataset each of 10.5, 3.7 and 3.2 per
mille belongs to is not stated in the sentence (l.615). Not HIGGS; nothing added to `benchmarks/`.

## Ambiguities and reproduction notes
1. **Students see more data than teachers.** Teachers early-stop on the validation rows; students train on them
   (l.437). For Criteo and the production data the validation rows are the most recent ones, adjacent to the test day.
   "Students beat teachers" therefore mixes distillation with extra, temporally closer data. In this project the
   student (E032) trains on the same 10M rows as its teachers and read 0.90030 against the ensemble's 0.90116 (agenda
   Next up 2a), consistent with the confound.
2. The baselines' absolute AUCs are not readable here, so whether they were tuned as hard as in BARS (card
   arxiv:2009.05794, where tuned models sit within about 0.001 on Criteo) cannot be checked. A 3.2-5 per mille gain on
   Criteo is several times the whole spread of tuned models there.
3. "D better than M" is confounded by the choice of the best single architecture for the D teachers (l.585).
4. **Title.** arXiv lists the paper as "Ensemble Knowledge Distillation for CTR Prediction"; the source itself is the
   CIKM '20 camera-ready, `\title{Ensembled CTR Prediction via Knowledge Distillation}` (l.33; `\acmConference[CIKM '20]`,
   l.23). The BibTeX keeps arXiv's title, which `lit verify` checks, and names the published title in `note`.

## Ideas to test
- **No new experiment.** E032 already measures ensemble distillation under a clean protocol. The variant this paper
  suggests, letting the student train on rows its teachers did not, would here mean training on validation rows and is
  excluded by the selection protocol.

## Citation

```bibtex
@InProceedings{Zhu2020EnsembledCP,
 author = {Jieming Zhu and Jinyang Liu and Weiqi Li and Jincai Lai and Xiuqiang He and Liang Chen and Zibin Zheng},
 booktitle = {Proceedings of the 29th ACM International Conference on Information \& Knowledge Management},
 title = {Ensemble Knowledge Distillation for CTR Prediction},
 year = {2020},
 eprint = {2011.04106},
 archivePrefix = {arXiv},
 note = {Published in CIKM '20 under the title ``Ensembled CTR Prediction via Knowledge Distillation''}
}
```
