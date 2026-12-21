# Reports

This folder holds a paper-ready write-up of each study in the project, one folder per issue or experiment. Each
folder has the report (README.md), its figures (PNG for Markdown, PDF for LaTeX), its tables (CSV, Markdown and
LaTeX) and the BibTeX of the papers it cites. `labmind writeup <id>` refreshes the generated parts from the runs
and memory and keeps the rest of the text.

<!-- labmind:begin index -->
| Report | Kind | Title | State | Summary |
| :-- | :-- | :-- | :-- | :-- |
| [E001-reproduce-table-1-dn-complete-under-both](E001-reproduce-table-1-dn-complete-under-both/README.md) | experiment | Reproduce Table 1 DN complete at 200 epochs and at the first early-st… | completed, result inconclusive | Baldi, Sadowski and Whiteson report a test AUC of 0.885 ± 0.002 over five initializations for a deep network with four hidden layers of 300 tanh units on the c… |
| [E004-6-layer-dn-5-hidden-layers-of-300-under](E004-6-layer-dn-5-hidden-layers-of-300-under/README.md) | experiment | 6-layer DN (5 hidden layers of 300) under the authors' 2014 stopping… | completed, result supported | Baldi, Sadowski and Whiteson list their strongest HIGGS network, DN 6 layers (five hidden layers of 300 tanh units in this project's reading), at test AUC 0.89… |
| [E005-validate-the-late-checkpoint-weight-aver](E005-validate-the-late-checkpoint-weight-aver/README.md) | experiment | Validate the late-checkpoint weight-average probe on the 6-layer DN r… | completed, result supported | On the Baldi et al. DN under its SGD recipe, averaging the weights of two snapshots 20 epochs apart separated the momentum-ramp plateau, where a run is still l… |
| [E006-modern-mlp-baseline-5x512-silu-adamw-cos](E006-modern-mlp-baseline-5x512-silu-adamw-cos/README.md) | experiment | Modern MLP baseline: 5x512 SiLU, AdamW, cosine schedule, batch 1024,… | completed, result refuted | A screen of six modern MLP configurations (AdamW, batch 1024, a cosine schedule, SiLU networks of 5 or 8 hidden layers of 512 or 1024 units; two seeds each) te… |
| [E032-distil-e028-s-five-seed-ensemble-into-on](E032-distil-e028-s-five-seed-ensemble-into-on/README.md) | experiment | Distil E028's five-seed ensemble into one 5x512 network | completed, result supported | E032 asked whether one network can keep most of what averaging E028's five networks gains. Three students with E028's 5x512 network and recipe were trained for… |
| [E033-eight-copy-symmetry-averaging-of-e028-at](E033-eight-copy-symmetry-averaging-of-e028-at/README.md) | experiment | Eight-copy symmetry averaging of E028 at evaluation | completed, result supported | E028, I003's final model and the project's current best configuration (a 5x512 SiLU MLP with BatchNorm; validation AUC 0.89878 ± 0.00013 over five seeds at its… |
| [E034-transformer-over-the-six-objects-with-th](E034-transformer-over-the-six-objects-with-th/README.md) | experiment | Transformer over the six objects with the high-level features as an e… | completed, result supported | A transformer over the six reconstructed objects of a HIGGS event (the lepton, the missing energy and four jets), with the seven high-level masses as one more… |
| [E040-tabm-with-four-weight-sharing-members-on](E040-tabm-with-four-weight-sharing-members-on/README.md) | experiment | TabM with four weight-sharing members on E028's 5x512 BatchNorm MLP | completed, result refuted | E040 tested TabM, which trains several weight-sharing members of one network and averages them [@Gorishniy2024TabMAT], on the 40-epoch MLP recipe of E035 with… |
| [E041-object-transformer-with-part-pair-featur](E041-object-transformer-with-part-pair-featur/README.md) | experiment | Object transformer with ParT pair features as attention biases | completed, result supported | E041 adds attention biases to E034's transformer over the six HIGGS objects: for each of the 15 object pairs, ParT's four pair features (ln ΔR, ln k_T, ln z, l… |
| [E045-final-ensemble-q018-s-transformer-seeds](E045-final-ensemble-q018-s-transformer-seeds/README.md) | experiment | Final ensemble: q018's transformer seeds with E031's five MLPs, chose… | completed, result refuted | E045 selected the final model of the search for the highest AUC on the HIGGS benchmark from four candidates fixed before the results of the transformer screens… |
| [E047-validation-auc-against-the-number-of-tra](E047-validation-auc-against-the-number-of-tra/README.md) | experiment | Validation AUC against the number of training rows for E035's MLP and… | completed, result refuted | E047 measured how much more training rows of the same kind could add to the project's two recipes, and whether either could reach the project's target AUC of 0… |
| [E049-capacity-of-the-object-transformer-at-10](E049-capacity-of-the-object-transformer-at-10/README.md) | experiment | Capacity of the object transformer at 10M rows: ParT's width or ParT'… | running, result pending | – |
| [E050-two-more-e041-seeds-for-the-transformer](E050-two-more-e041-seeds-for-the-transformer/README.md) | experiment | Two more E041 seeds for the transformer ensemble | completed, result supported | Averaging five seeds of E041's object transformer instead of three raises the ensemble's validation AUC from 0.910938 (T, the final model chosen in E045) to 0.… |
| [I001-dn-complete-below-table-1](I001-dn-complete-below-table-1/README.md) | issue | Paper-protocol DN/complete is 0.020 test AUC below Table 1 (0.865 vs… | resolved, step 6 of 6 (final report) | The deep network of Baldi et al. with complete features reaches a test AUC of 0.885 ± 0.002 (mean ± SD over five initializations) in their Table 1 [@Baldi2014S… |
| [I002-modern-mlp-peaks-early-then-memorizes](I002-modern-mlp-peaks-early-then-memorizes/README.md) | issue | Modern AdamW MLPs peak at epochs 11-29, then lose up to 0.031 val AUC… | mitigated, step 6 of 6 (final report) | Modern MLPs trained by AdamW on the full HIGGS data peaked at epochs 11-29 and then lost up to 0.031 val AUC by their final weights; the 5x512 recipe at learni… |
| [I003-deep-modern-mlp-collapses-to-constant](I003-deep-modern-mlp-collapses-to-constant/README.md) | issue | Unnormalized SiLU MLPs under AdamW collapse to a constant output afte… | resolved, step 6 of 6 (final report) | – |
| [I004-labmind-tables-read-best-epoch-not-final](I004-labmind-tables-read-best-epoch-not-final/README.md) | issue | labmind compare, leaderboard and writeup read metrics at the best-val… | open, step 1 of 6 (problem and evidence) | – |
| [I005-batchnorm-ema-readouts-use-live-statistics](I005-batchnorm-ema-readouts-use-live-statistics/README.md) | issue | Weight-EMA readouts of BatchNorm networks use the live network's runn… | resolved, step 6 of 6 (final report) | A weight EMA of a BatchNorm network is read with BatchNorm statistics, and the training code read every EMA with the running statistics of the live network, wh… |
| [I006-batchnorm-mlp-memorizes-late-in-the-cosi](I006-batchnorm-mlp-memorizes-late-in-the-cosi/README.md) | issue | BatchNorm MLP memorizes late in the cosine anneal: its 1-epoch EMA pe… | wontfix, step 6 of 6 (final report) | With BatchNorm before each activation, the 5x512 SiLU MLP of I003's final model (E028) reaches its best validation AUC at epochs 70-75 of a 120-epoch cosine, w… |
| [I007-uci-higgs-repeats-background-events-acro](I007-uci-higgs-repeats-background-events-acro/README.md) | issue | UCI HIGGS repeats background events across its splits: 4.6% of valida… | wontfix, step 3 of 6 (fix experiments) | – |
| [I008-tabm-s-first-layer-adapters-switch-off-t](I008-tabm-s-first-layer-adapters-switch-off-t/README.md) | issue | TabM's first-layer adapters switch off the six azimuthal angles in ev… | wontfix, step 1 of 6 (problem and evidence) | This issue was closed without a study on 2026-12-19 by the user's decision: the project's priority became the highest AUC, and TabM had already left the plan u… |
| [I009-icloud-sync-leaves-stale-checkpoints-and](I009-icloud-sync-leaves-stale-checkpoints-and/README.md) | issue | iCloud sync leaves stale checkpoints and conflict copies in runs/ | wontfix, step 1 of 6 (problem and evidence) | – |
| [I010-object-transformers-at-part-s-width-or-d](I010-object-transformers-at-part-s-width-or-d/README.md) | issue | Object transformers at ParT's width or depth overfit from epochs 25-2… | open, step 1 of 6 (problem and evidence) | – |

The best configurations by `val_auc` (higher is better; mean ± standard deviation over seeds; 27 test-set evaluations in the project so far):

| Rank | Run folder | Config | Seeds | val_auc | test |
| --: | :-- | :-- | --: | --: | --: |
| 1 | e049-objformer-d8 | `405d818676` | 1 | 0.9082 | – |
| 2 | e041-objformer-pairs | `da6f2828b5` | 5 | 0.9080 ± 0.0001 | – |
| 3 | e049-objformer-w128 | `4f3d0b421f` | 1 | 0.9076 | – |
| 4 | e034-objformer | `b3446b2f12` | 3 | 0.9062 ± 0.0003 | – |
| 5 | e034-lrcheck-4e-3 | `1190a6fccd` | 1 | 0.9028 | – |

The final models (experiments with `stage: final`):

| Experiment | Title | Status | Result |
| :-- | :-- | :-- | :-- |
| [E003](../memory/experiments/E003-final-model-paper-protocol-dn-trained-to.md) | Final model: paper-protocol DN trained to the published length, 5 see… | completed | supported |
| [E022](../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) | Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seed… | completed | supported |
| [E028](../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) | Final model of I003: I002's final configuration with BatchNorm before… | completed | supported |
| [E045](../memory/experiments/E045-final-ensemble-q018-s-transformer-seeds.md) | Final ensemble: q018's transformer seeds with E031's five MLPs, chose… | completed | refuted |

Updated 2026-12-21 by labmind 0.2.0.
<!-- labmind:end index -->
