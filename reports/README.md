# Reports

This folder holds a paper-ready write-up of each study in the project, one folder per issue or experiment. Each
folder has the report (README.md), its figures (PNG for Markdown, PDF for LaTeX), its tables (CSV, Markdown and
LaTeX) and the BibTeX of the papers it cites. `labmind writeup <id>` refreshes the generated parts from the runs
and memory and keeps the rest of the text.

<!-- labmind:begin index -->
| Report | Kind | Title | State | Summary |
| :-- | :-- | :-- | :-- | :-- |
| [E001-reproduce-table-1-dn-complete-under-both](E001-reproduce-table-1-dn-complete-under-both/README.md) | experiment | Reproduce Table 1 DN complete at 200 epochs and at the first early-st… | completed, result inconclusive | Baldi, Sadowski and Whiteson report a test AUC of 0.885 ± 0.002 over five initializations for a deep network with four hidden layers of 300 tanh units on the c… |
| [I001-dn-complete-below-table-1](I001-dn-complete-below-table-1/README.md) | issue | Paper-protocol DN/complete is 0.020 test AUC below Table 1 (0.865 vs… | investigating, step 3 of 6 (fix experiments) | – |

The best configurations by `val_auc` (higher is better; mean ± standard deviation over seeds; 4 test-set evaluations in the project so far):

| Rank | Run folder | Config | Seeds | val_auc | test |
| --: | :-- | :-- | --: | --: | --: |
| 1 | baldi2014-dn-all-200 | `e5ba492053` | 2 | 0.8673 ± 0.0016 | 0.8654 ± 0.0029 |
| 2 | calibrate | `3ec2472cc5` | 1 | 0.8367 | – |
| 3 | smoke-e002-src | `3c93454b47` | 1 | 0.7649 | – |
| 4 | smoke-e002-cont, smoke-e002-cut | `01d522282d` | 2 | 0.7636 ± 0.0000 | – |
| 5 | smoke | `6a019940f9` | 1 | 0.6678 | – |

Updated 2026-12-10 by labmind 0.2.0.
<!-- labmind:end index -->
