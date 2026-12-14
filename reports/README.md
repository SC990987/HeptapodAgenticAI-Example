# Reports

This folder holds a paper-ready write-up of each study in the project, one folder per issue or experiment. Each
folder has the report (README.md), its figures (PNG for Markdown, PDF for LaTeX), its tables (CSV, Markdown and
LaTeX) and the BibTeX of the papers it cites. `labmind writeup <id>` refreshes the generated parts from the runs
and memory and keeps the rest of the text.

<!-- labmind:begin index -->
| Report | Kind | Title | State | Summary |
| :-- | :-- | :-- | :-- | :-- |
| [E001-reproduce-table-1-dn-complete-under-both](E001-reproduce-table-1-dn-complete-under-both/README.md) | experiment | Reproduce Table 1 DN complete at 200 epochs and at the first early-st… | completed, result inconclusive | Baldi, Sadowski and Whiteson report a test AUC of 0.885 ± 0.002 over five initializations for a deep network with four hidden layers of 300 tanh units on the c… |
| [E006-modern-mlp-baseline-5x512-silu-adamw-cos](E006-modern-mlp-baseline-5x512-silu-adamw-cos/README.md) | experiment | Modern MLP baseline: 5x512 SiLU, AdamW, cosine schedule, batch 1024,… | completed, result refuted | A screen of six modern MLP configurations (AdamW, batch 1024, a cosine schedule, SiLU networks of 5 or 8 hidden layers of 512 or 1024 units; two seeds each) te… |
| [I001-dn-complete-below-table-1](I001-dn-complete-below-table-1/README.md) | issue | Paper-protocol DN/complete is 0.020 test AUC below Table 1 (0.865 vs… | resolved, step 6 of 6 (final report) | The deep network of Baldi et al. with complete features reaches a test AUC of 0.885 ± 0.002 (mean ± SD over five initializations) in their Table 1 [@Baldi2014S… |
| [I002-modern-mlp-peaks-early-then-memorizes](I002-modern-mlp-peaks-early-then-memorizes/README.md) | issue | Modern AdamW MLPs peak at epochs 11-29, then lose up to 0.031 val AUC… | investigating, step 3 of 6 (fix experiments) | – |

The best configurations by `val_auc` (higher is better; mean ± standard deviation over seeds; 9 test-set evaluations in the project so far):

| Rank | Run folder | Config | Seeds | val_auc | test |
| --: | :-- | :-- | --: | --: | --: |
| 1 | baldi2014-dn-all-published | `21642f2c1e` | 5 | 0.8831 ± 0.0018 | 0.8836 ± 0.0019 |
| 2 | modern-mlp-adamw-lr4e-3 | `b3b31322e2` | 2 | 0.8723 ± 0.0001 | – |
| 3 | modern-mlp-adamw-lr1e-3 | `f036f28c2c` | 2 | 0.8718 ± 0.0007 | – |
| 4 | modern-mlp-adamw | `2e42d05b76` | 2 | 0.8711 ± 0.0008 | – |
| 5 | modern-mlp-adamw-120ep | `6f10c8bd25` | 2 | 0.8711 ± 0.0007 | – |

The final models (experiments with `stage: final`):

| Experiment | Title | Status | Result |
| :-- | :-- | :-- | :-- |
| [E003](../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) | Final model: paper-protocol DN trained to the published length, 5 see… | completed | supported |

Updated 2026-12-14 by labmind 0.2.0.
<!-- labmind:end index -->
