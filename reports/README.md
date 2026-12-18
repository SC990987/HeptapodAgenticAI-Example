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
| [I002-modern-mlp-peaks-early-then-memorizes](I002-modern-mlp-peaks-early-then-memorizes/README.md) | issue | Modern AdamW MLPs peak at epochs 11-29, then lose up to 0.031 val AUC… | mitigated, step 6 of 6 (final report) | Modern MLPs trained by AdamW on the full HIGGS data peaked at epochs 11-29 and then lost up to 0.031 val AUC by their final weights; the 5x512 recipe at learni… |
| [I003-deep-modern-mlp-collapses-to-constant](I003-deep-modern-mlp-collapses-to-constant/README.md) | issue | Unnormalized SiLU MLPs under AdamW collapse to a constant output afte… | resolved, step 6 of 6 (final report) | – |
| [I004-labmind-tables-read-best-epoch-not-final](I004-labmind-tables-read-best-epoch-not-final/README.md) | issue | labmind compare, leaderboard and writeup read metrics at the best-val… | open, step 1 of 6 (problem and evidence) | – |
| [I005-batchnorm-ema-readouts-use-live-statistics](I005-batchnorm-ema-readouts-use-live-statistics/README.md) | issue | Weight-EMA readouts of BatchNorm networks use the live network's runn… | resolved, step 6 of 6 (final report) | A weight EMA of a BatchNorm network is read with BatchNorm statistics, and the training code read every EMA with the running statistics of the live network, wh… |
| [I006-batchnorm-mlp-memorizes-late-in-the-cosi](I006-batchnorm-mlp-memorizes-late-in-the-cosi/README.md) | issue | BatchNorm MLP memorizes late in the cosine anneal: its 1-epoch EMA pe… | investigating, step 3 of 6 (fix experiments) | – |

The best configurations by `val_auc` (higher is better; mean ± standard deviation over seeds; 19 test-set evaluations in the project so far):

| Rank | Run folder | Config | Seeds | val_auc | test |
| --: | :-- | :-- | --: | --: | --: |
| 1 | i003-wd4e-2-bn | `66abf80829` | 3 | 0.8934 ± 0.0002 | – |
| 2 | i003-final-wd4e-2 | `ece0601371` | 5 | 0.8932 ± 0.0002 | – |
| 3 | i003-final | `1732524321` | 5 | 0.8916 ± 0.0002 | – |
| 4 | i003-wd2e-2-bn | `92e932d6a4` | 3 | 0.8913 ± 0.0002 | – |
| 5 | baldi2014-dn6-all-published | `0e71ceec0f` | 3 | 0.8890 ± 0.0006 | – |

The final models (experiments with `stage: final`):

| Experiment | Title | Status | Result |
| :-- | :-- | :-- | :-- |
| [E003](../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) | Final model: paper-protocol DN trained to the published length, 5 see… | completed | supported |
| [E022](../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) | Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seed… | completed | supported |
| [E028](../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) | Final model of I003: I002's final configuration with BatchNorm before… | completed | supported |

Updated 2026-12-17 by labmind 0.2.0.
<!-- labmind:end index -->
