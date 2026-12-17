# Unnormalized SiLU MLPs trained by AdamW collapse to a constant output

<!-- labmind:begin facts -->
This report documents issue [I003-deep-modern-mlp-collapses-to-constant](../../memory/issues/I003-deep-modern-mlp-collapses-to-constant.md), which has status resolved and severity medium. All 6 steps of the fix workflow are done, so this is the final report.

The problem is measured by `val_auc_fall_max` (lower is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E023](../../memory/experiments/E023-i003-screen-controls-three-collapses-rep.md) (screening, completed), [E024](../../memory/experiments/E024-layernorm-before-the-activation-against.md) (screening, completed), [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md) (screening, completed), [E026](../../memory/experiments/E026-adam-beta2-0-95-instead-of-0-999-against.md) (screening, completed), [E027](../../memory/experiments/E027-layernorm-with-residual-connections-at-d.md) (screening, completed), [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) (final, completed), [E029](../../memory/experiments/E029-batchnorm-at-weight-decay-4e-2-instead-o.md) (confirmation, completed), and [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (final, completed). The runs in this report have been evaluated on the test set 10 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I003-deep-modern-mlp-collapses-to-constant` (labmind 0.2.0, 2026-12-17); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary Unnormalized SiLU MLPs trained by AdamW on the 10 million HIGGS training rows collapsed to a constant output
in 12 runs: every seed at depth 8, with dropout and at weight decay 4e-2, and 1 of the 8 runs of I002's final 120-epoch
recipe; a few batches of very large loss left whole hidden layers dead, and only the runs at strong weight decay
recovered. In a 40-epoch screen of four fixes from the literature, BatchNorm between each hidden layer's linear map and
its SiLU [@Ioffe2015BatchNA] left 0 of 6 seeds failing in the two collapsing settings where all 6 controls failed
(Fisher one-sided p = 0.0011), with the largest fall of val AUC between two epochs (auc_fall_max) at most 0.00068
against 0.0215 to 0.3709. In I003's final model, I002's recipe with BatchNorm trained for 120 epochs with seeds 4 to 8,
no seed failed (auc_fall_max 0.0011 to 0.0019, where I002's final model failed in two of the same seeds), and the
1-epoch weight EMA kept at its best val AUC, with BatchNorm statistics re-estimated for the averaged weights, reached
val AUC 0.89878 ± 0.00013. Its registered test evaluation gave AUC 0.89905 ± 0.00016. That is 0.00734 above I002's final
model, paired by seed at the checkpoints each keeps (95% CI +0.00508 to +0.00961; at the final weights it lies 0.0067
below I002's on validation), and 0.00605 above the 0.893 that the paper reports without a spread for its 6-layer network
[@Baldi2014Searching], reached with 2.9 times that network's parameters in our count and about half the training
arithmetic of our reproduction of the paper's Table 1 network. Whether it lies above our own five-seed measurement of
the 6-layer network waits for E004. BatchNorm brings a cost that the kept EMA avoids: under weight decay the network
memorizes late in the anneal and its live val AUC falls by 0.0105 from its peak by epoch 120, a problem that issue I006
follows.

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The problem shows in these runs, listed in the issue's `evidence` field:

| Run | State | Seed | Best val_auc | At epoch | val_auc_fall_max at that checkpoint |
| :-- | :-- | :-- | --: | --: | --: |
| `modern-mlp-adamw-8x512/313046bbf4-s1` | completed | 1 | 0.8547 | 3 | not logged |
| `modern-mlp-adamw-8x512/313046bbf4-s2` | completed | 2 | 0.8621 | 6 | not logged |
| `i002-final/e436bf34ef-s7` | completed | 7 | 0.8874 | 119 | not logged |

The issue also cites [E008](../../memory/experiments/E008-depth-8-hidden-layers-of-512-against-5-m.md), [E015](../../memory/experiments/E015-dropout-0-1-on-every-hidden-layer-of-the.md), [E016](../../memory/experiments/E016-dropout-0-2-on-every-hidden-layer-of-the.md), `script:analysis/i002_screen_diagnosis.py`, [E020](../../memory/experiments/E020-weight-decay-4e-2-against-2e-2-for-the-l.md), `script:analysis/i002_confirm_diagnosis.py`, [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md), `script:analysis/i002_final_diagnosis.py`, `script:analysis/i003_evidence.py`, [E023](../../memory/experiments/E023-i003-screen-controls-three-collapses-rep.md), [E024](../../memory/experiments/E024-layernorm-before-the-activation-against.md), [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md), [E026](../../memory/experiments/E026-adam-beta2-0-95-instead-of-0-999-against.md), [E027](../../memory/experiments/E027-layernorm-with-residual-connections-at-d.md), `script:analysis/i003_screen_readout.py`, `script:analysis/i003_screen_diagnosis.py`, and `script:analysis/i003_screen_figures.py` as evidence.
<!-- labmind:end evidence -->

MLPs of SiLU units without normalization or residual connections, trained by AdamW with batch 1024 and a cosine
schedule on the 10,000,000 training rows of the paper's split, can lose all discrimination within an epoch or two. In
the 11 collapses seen at validation the val AUC of the live weights falls by 0.23-0.37 between two epochs, from
0.73-0.85, and its lowest value is 0.47-0.50: the network gives every event nearly the same score.
All 50 runs of these recipes (q006, E006-E010, and the I002 study, E011-E022) went through one code path,
`analysis/i003_evidence.py`; they are 48 distinct trainings, since E011's seeds 1 and 2 repeat E007's lr-4e-3 runs
record for record. A run counts as collapsed when a validation evaluation after epoch 1 lies below 0.6, or when a
2,000-step running mean of the training BCE after epoch 1 reaches 0.68, close to the entropy of the 53% base rate
(0.6913). Twelve runs collapse (Figure 1): both seeds at depth 8 (E008: 8x512, lr 2e-3, weight decay 1e-4), all six
with dropout 0.1 or 0.2 on every hidden layer (E015, E016: 5x512, lr 4e-3, weight decay 1e-4), all three at weight
decay 4e-2 (E020) and one of the eight runs of I002's final configuration (E019 and E022: weight decay 2e-2 over 120
epochs; 1 of 8, Clopper-Pearson 95% interval 0.003-0.527). The eight runs at weight decay 1e-4 end with a constant
output; the four at 2e-2 or 4e-2 recover, after evaluations below 0.6 at epochs 6, 8 and 13 (E020 seed 2), 5-9 and 12
(E020 seed 3) and 41 (E022 seed 7), while E020 seed 1 reaches the base-rate entropy only between evaluations. None of
the other 36 runs collapses, across learning rates 1e-3 to 4e-3, widths 512 and 1024, 40 and 120 epochs, weight decay
1e-4 to 2e-2, symmetry copies and cut-out.

![Live val AUC per epoch, one line per seed. (a) 8x512 (E008) against 5x512 (E006) at lr 2e-3 and weight decay 1e-4,
two seeds each. (b) Dropout 0.1 (E015) and 0.2 (E016) against no dropout (E011) at lr 4e-3 and weight decay 1e-4,
three seeds each. (c) Weight decay 4e-2 (E020) against 2e-2 (E014) at lr 4e-3 over 40 epochs, three seeds each. (d)
Weight decay 2e-2 over 120 epochs: E019 seeds 1-3 and E022 seeds 4-8, seed 7 in red. Below the dotted line at 0.6 a
validation evaluation counts as a collapse.](figures/i003-collapse-curves.png)

The issue metric, `auc_fall_max`, is the largest fall of the live val AUC between two consecutive validation
evaluations (one per epoch) over a whole run; lower is better. It is 0.2268-0.3709 in the 11 collapses seen at
validation and 0.0215 in E020's seed 1 (Figure 2). The 36 runs without a collapse give 0.0004-0.0085, apart from
one-epoch dips of 0.0171 in E017 seed 2 (into epoch 12), 0.0128 in E019 seed 3 (epoch 35), 0.0476 in E022 seed 6
(epoch 38) and 0.0760 in E022 seed 8 (epoch 33), all at lr 4e-3. The slow decline of I002 adds little to the metric:
E009 loses 0.0233-0.0252 from its peak over about 100 epochs without falling by more than 0.0025 between two epochs.
The lowest val AUC after epoch 1 was set aside as a metric, because in 29 of the 36 runs without a collapse it is the
readout after epoch 2 or 3 (0.8382-0.8511) and measures early training instead. The tables labmind generates read an
issue metric at the epoch of the best val AUC, which precedes every collapse that ends a run (issue I004), so this
study reads `auc_fall_max` over each run's whole history with a readout script.

![auc_fall_max for each of the 50 runs, one dot per seed, by setting, on a log scale. Blue: runs that collapse at
least once; grey: the others. The q006 settings use lr 2e-3, weight decay 1e-4 and 40 epochs unless stated; the I002
settings use lr 4e-3, weight decay 1e-4 and 40 epochs unless stated.](figures/i003-auc-fall.png)

In every collapse a hidden layer stops responding. A unit is counted as dead when its largest pre-activation over the
first 20,000 validation rows is below −10, so that its SiLU output stays within 4.6e-4 of zero and its gradient
vanishes. At the final weights of the eight runs that end collapsed one hidden layer is wholly dead (layer 8 or 7 at
depth 8, layer 5 at dropout 0.1, layer 4 at dropout 0.2; Figure 3), and the square root of AdamW's second-moment
estimate is 0 in every hidden weight matrix at depth 8 and at most 8.3e-12 at dropout 0.1, so no update reaches
them (`analysis/q006_checkpoints.py` section 5, `analysis/i002_screen_diagnosis.py` section 1). Dead units are not
confined to the collapses: at weight decay 1e-4 without dropout, 8-14, 30-37, 80-83 and 96-97% of hidden layers 2-5
are dead at the final weights (E011), while weight decay 1e-2 or 2e-2 over 40 epochs leaves at most 6% of layer 5 and
none elsewhere (E013, E014). What holds a unit dead depends on the decay (Figure 4). At weight decay 1e-4 the dead units
of layers 3-5 have biases near zero (median −0.33 in E011, −0.15 in E008), so their incoming weights carry them below
−10. At 2e-2 over 120 epochs 1,559 of the 1,560 dead units of layers 3-5 have a bias below −10 (median −13.36), with
incoming weights 16-56 times smaller in norm than those of the live units (medians; `analysis/i002_final_diagnosis.py`
section 1g). In this code AdamW's decoupled decay acts on the weight matrices only (`make_optimizer` in
`src/higgs/train.py`); it shrinks a dead unit's weights, moves its pre-activation toward its bias and so keeps it dead.
A bias below −10 is not enough on its own: 21% of the 10,728 live units of the same layers also have one. Each
collapse follows a rise of the training loss. Before the dropout runs jump, the running training BCE rises 0.0345-0.0833
above its minimum while the control of the same seed rises by at most 0.0010 between two records, and E022 seed 7's
jump is a rise of 0.2319 between the last record of epoch 40 and the first of epoch 41, at a learning rate 0.76 of its
peak. Whether the spike kills the layer or the dying layer drives the spike is not separated.

![Dead units per hidden layer at the final weights (largest pre-activation over the first 20,000 validation rows below
−10), one dot per seed. (a) lr 4e-3 over 40 epochs: weight decay 1e-4 (E011), 1e-2 (E013), 2e-2 (E014) and 4e-2
(E020), and dropout 0.1 (E015) and 0.2 (E016) at weight decay 1e-4. (b) Weight decay 2e-2 over 120 epochs, E019 and
E022, seed 7 in red. (c) lr 2e-3 and weight decay 1e-4: 5x512 (E006) and 8x512 (E008).](figures/i003-dead-units.png)

![Biases of the units of hidden layers 3-5 at the final weights, dead (blue) and live (grey). (a) Weight decay 2e-2
over 120 epochs, E019 and E022, eight runs. (b) Weight decay 1e-4 over 40 epochs, E011, three runs. The dotted line
marks −10.](figures/i003-dead-bias.png)

Four cheap explanations were checked and ruled out. A particular batch does not cause the spike: arms of one seed
share the initialization of an architecture and the order of the training rows (each epoch's permutation comes from a
generator seeded with the seed and the epoch, `src/higgs/train.py` l.370), so the dropout arms see exactly the batches
of E011, which never spikes. Every parameter of the 50 final checkpoints is finite, so no overflow is involved. The
inputs are the released features, already scaled (`src/higgs/data.py`), and no unit of hidden layer 1 is dead in any
run. A collapsed network stores one score for all 500,000 validation events (0.52981-0.53002 in the dropout runs),
which gives an AUC of exactly 0.5, so the evaluation reports the output faithfully. Training is deterministic on this
machine for a given configuration and seed (E011 against E007), so a collapse can be replayed with finer logging of
the step where each layer dies; no replay has been run. Three triggers are measured (depth 8, dropout and weight decay
4e-2), and the 120-epoch recipe at 2e-2 collapses rarely; how depth and dropout raise the chance of a collapse, through
the growth of activations across unnormalized layers or through dropout's train-mode noise and its 1/(1−p)
rescaling, is not separated.

## 2. Fixes from the literature
The search (2026-12-15) named the problem as several fields do: dead or dying units of gated activations; dormant
neurons and loss of plasticity in deep reinforcement learning and continual learning, with the recycling or
resetting of units; loss spikes and instability in the training of large models, with update clipping and Adam's ε
and β2; and the training of deep networks without normalization. Each phrasing became arXiv queries by title and
abstract, and the forward citations of the dormant-neuron study [@Sokar2023TheDN] and of StableAdamW
[@Wortsman2023StableAL] were followed in Semantic Scholar; the queries and the papers seen but not carded are in the
issue's Literature section. Fourteen new paper cards were made and four existing ones re-read; every card verifies
against its source. No paper studies the collapse of a tabular network, or any tabular task at 10M rows scored by
AUC. The tabular papers report accuracy or error on data sets of up to 1.2M rows [@Gorishniy2021Revisiting], and
RMSE on up to 13M rows in TabM's check on large data [@Gorishniy2024TabMAT]. AUC appears only on far smaller data
sets: in TabM, per data set on three classification sets of 109,341 to 267,645 training rows, and in an appendix figure
that repeats the main comparison with ROC-AUC on the two-class sets, in a benchmark whose largest training set has 723K
rows [@Gorishniy2024TabMAT]; in RealMLP, as benchmark averages of 1 − AUC over data sets of at most 500,000 rows, HIGGS
subsampled to that size among them [@Holzmller2024Better]; and on Tox21 and HTRU2, of about 12,000 and 17,898 rows
[@Klambauer2017SelfNormalizingNN]. The evidence on the mechanism comes from continual learning,
reinforcement learning, language and vision-language models, translation and convolutional networks, often as
figures or single runs. The candidates are ranked by their expected effect on the collapse per
unit of cost, and fixes that prevent the fall rank above repairs of dead units: of the units of a continual-learning
network found strictly dead at the end of a task, 0.059 were active 100 tasks later under Adam, against 0.667 under
SGD with momentum [@Fang2026Do], and none of the eight networks here that collapsed at weight decay 1e-4 recovered
(Section 1).

| Rank | Fix | Source | Mechanism addressed | Reported effect and setting | Cost here | Decision |
| --: | :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | Layer or batch normalization before the activation (`model.norm`) | [@Ba2016LayerN]; [@Ioffe2015BatchNA]; [@Lyle2024DisentanglingTC]; [@Fang2026Do]; [@Kadra2021Welltuned]; [@Klambauer2017SelfNormalizingNN] | Re-centres the pre-activations at every step; layer normalization is invariant to a shift of all of a layer's incoming weights | Layer normalization with weight decay "highly effective" against plasticity loss, and an MLP struggled without the mean subtraction of batch normalization, though centred inputs alone recovered most of that benefit (continual benchmarks under Adam, the MLP at learning rate 1e-5, figures); a ResNet-20 without normalization fell to chance in 10 of 10 runs, while with batch normalization its accuracy eroded from 0.78 to 0.75 without a fall (continual ImageNet, SGD with momentum, step size 0.01 without and 0.03 with batch normalization); batch normalization 68.90 against 67.75 balanced accuracy (98K-row Higgs subset, one split); MiniBooNE accuracy 0.9313 with layer and 0.9262 with batch normalization against 0.9250 without (one split). Against: over 121 UCI data sets an unnormalized ReLU network ranked above both (average rank differences −0.240, against −0.198 with layer and +0.504 with batch normalization; accuracy); dead units still accumulated under online normalization (continual MNIST) [@Dohare2023MaintainingPI] | Config only; 0.4-0.5 h per seed at 5x512 | Test both |
| 2 | Adam β2 0.95 instead of 0.999 (`optim.betas`) | [@Wortsman2023StableAL]; [@Bai2025AdaptivePT]; [@Holzmller2024Better]; [@Shazeer2018AdafactorAL]; [@Tang2026BeyondQL] | A second-moment estimate that lags the gradient after a quiet period and inflates the step | Loss spikes "can be avoided by reducing the β2" (CLIP models, figures); fewer spikes at lower β2 (187M-parameter language model); β2 0.999 instead of RealMLP's 0.95 raises the benchmark's shifted geometric mean of classification error by 2.0% relative (approximate 95% CI 1.6-2.4%, learning rate re-tuned; tabular meta-train benchmark). Against: without warm-up and without momentum (β1 = 0), β2 0.99 left training unstable (0.4 BLEU, against 0.1 at 0.999), while momentum alone (β1 0.9) gave 23.1 (translation, one BLEU per setting); in phase diagrams of six small models, four trained full-batch, periodic loss spikes were detected at β1 0.9 with β2 0.95 (figure) | Config only | Test |
| 3 | Residual connections with normalization (`model.residual`) | [@He2016IdentityMI]; [@Fang2026Do]; [@Holzmller2024Better]; [@Gorishniy2021Revisiting] | Lets the layers above read around a dead layer: the shortcut carries the signal and the gradient past it | With batch normalization a silent inner layer (50-64 of 64 channels) left the head's inputs working through the shortcut and accuracy eroded from 0.78 to 0.75 without a fall, while without normalization the network fell to chance (continual ImageNet, SGD with momentum); tuned ResNet 0.244 ± 0.001 against tuned MLP 0.252 ± 0.001 classification error (500K-row Higgs; mean over ten splits ± an approximate 95% CI); blocks with a "clear main path" easier to train deeper (tabular benchmarks) | Config only; about 0.55 h per seed at 8x512 | Test at depth 8 |
| 4 | Per-tensor update clipping | [@Shazeer2018AdafactorAL]; [@Wortsman2023StableAL] | Caps the step of a tensor whose second moment lags | Without warm-up and without momentum, update clipping took the unfactored optimizer from 0.1 to 21.5 BLEU and Adafactor's factored one from 0.2 to 22.4 (translation, one BLEU per setting); 28 of 30 loss spikes followed a spike of the patch-embedding layer's update RMS by 1-8 iterations, and the RMS of other layers did not predict them (CLIP) | Custom optimizer step and tests | After the replay |
| 5 | Larger Adam ε (`optim.eps`) | [@Bai2025AdaptivePT] | Bounds the step of weights whose √v fell below ε | Raising ε to 0.1 at the onset of a spike removed the instability (two-layer network, full batch, figure) | Config only | After the replay |
| 6 | Gradient-norm clipping (`train.grad_clip`) | [@Shazeer2018AdafactorAL]; [@Wortsman2023StableAL]; [@Gorishniy2024TabMAT] | Bounds the gradient; under Adam the step can still exceed the threshold | Clipping at norm 1 stabilized CLIP training but did worse than update clipping, and norm 2 did not; TabM clips at 1.0 by default (tabular) | Config only | After the replay, with logged gradient norms |
| 7 | Lower peak learning rate or a step-size ramp | [@Wortsman2023StableAL]; [@Fang2026Do] | Smaller steps | Spikes increase with the learning rate (CLIP); a step-size ramp at each task's start halved the switch-offs of units but did not delay the fall (continual ImageNet, SGD with momentum) | Config only | Set aside |
| 8 | Parametric or leaky activation | [@Holzmller2024Better]; [@Sokar2023TheDN]; [@Lyle2024DisentanglingTC] | Keeps a gradient below zero | Removing RealMLP's parametric activation raises the benchmark's shifted geometric mean of classification error by 0.5% relative (approximate 95% CI −0.2 to 1.2%), not significant; leaky ReLU "slightly decreases the number of dormant neurons but does not mitigate the issue" (deep reinforcement learning); a non-saturating activation does not resolve the shift of the pre-activation distribution (continual benchmarks) | New activation | Set aside |
| 9 | Decay on the biases | This study (Section 1) | Releases units that strong decay leaves behind a bias below −10 | Not tested in the papers read; RealMLP and FT-Transformer do not decay biases [@Holzmller2024Better; @Gorishniy2021Revisiting] | Small code | Set aside |
| 10 | Recycling dormant units | [@Sokar2023TheDN]; [@Dohare2023MaintainingPI] | Re-initializes dead units | Recycling at the default learning rate gave the best performance, a lower learning rate only reduced dormant neurons in part (deep reinforcement learning) | Moderate code | Set aside |
| 11 | Self-normalizing networks (SELU) | [@Klambauer2017SelfNormalizingNN] | Keeps activations near zero mean and unit variance | Best average rank among feed-forward networks on 121 UCI data sets (accuracy, one split each) | New activation, initialization and dropout | Set aside |
| 12 | Adaptive gradient clipping | [@Brock2021HighPerformanceLI] | Bounds each unit's gradient relative to its weights | Unit-wise clipping worked best, the last layer unclipped (normalizer-free ResNets, SGD, ImageNet) | New code | Set aside |

Normalization before the activation ranks first because it acts where the collapse happens. Placed between the
linear map and the nonlinearity, where the code's Block already allows it [@Ioffe2015BatchNA; @Ba2016LayerN], it
centres a layer's pre-activations at every step, and layer normalization is unchanged when all of a layer's incoming
weights shift together [@Ba2016LayerN], the kind of step that lowers a whole layer at once. Layer normalization
computes the same function in training and evaluation, so it suits the weight EMA that I002 chose as its readout,
whereas batch normalization evaluates with running statistics [@Ioffe2015BatchNA] that an averaged network does not
share. Both are screened, because [@Lyle2024DisentanglingTC] found the mean subtraction of batch normalization to
matter for an MLP, though at a learning rate of 1e-5, 400 times below the 4e-3 used here, and found that centring the
inputs recovered most of that benefit; and because online normalization did not stop dead units from accumulating in
continual MNIST [@Dohare2023MaintainingPI]. The inputs here are not centred (17 of the 28 features have training means
between 0.960 and 1.051, the other 11 within 0.00014 of zero; `analysis/i003_evidence.py`, section 0b), but they feed
hidden layer 1, where no unit died in any of the 50 runs (Section 1). Over 121 UCI data sets an unnormalized ReLU
network ranked above networks with either normalization [@Klambauer2017SelfNormalizingNN], so a normalization that
stops the collapse may still cost accuracy, which the screen measures. A lower β2 ranks second: it costs nothing, it is
RealMLP's default [@Holzmller2024Better], and it shortens the memory of the second-moment estimate from about 1,000
steps to 20, so that a weight whose gradient returns after a quiet period takes no outsized step, a mechanism that
[@Wortsman2023StableAL] and [@Bai2025AdaptivePT] tie to loss spikes. It may not suffice. In phase diagrams of six
small models, four trained full-batch, the spiking phase lies where 1 − β2 ≤ C_L(1 − β1), with C_L estimated at
3.49-3.72 from the exponents of the walls, and periodic spikes were detected at β1 0.9 with β2 0.95 in all six
[@Tang2026BeyondQL]. In Adafactor's translation runs without warm-up, momentum alone (β1 0.9) gave 23.1 BLEU where
β2 0.99 without momentum gave 0.4 [@Shazeer2018AdafactorAL]; the runs here use β1 0.9 and a warm-up epoch. Whether
the spikes here come from lagging second moments is not measured. A replay of a collapse, which the determinism of
training allows, will log every weight matrix's update RMS and decide whether update clipping, a larger ε or gradient
clipping (ranks 4-6) are worth testing; in [@Wortsman2023StableAL] the RMS spikes of the patch-embedding layer, the
network's input layer, preceded 28 of 30 loss spikes, and those of other layers did not predict them. Residual
connections are screened at depth 8 together with layer normalization. They let the layers above read around a dead
layer rather than prevent it: in [@Fang2026Do], under SGD with momentum, a residual network whose inner layer went
silent kept learning through the shortcut, its accuracy eroding from 0.78 to 0.75, while the same network without
normalization fell to chance in 10 of 10 runs.

The rest are set aside. A lower peak learning rate also lengthens AdamW's averaging timescale 1/(lr × wd)
[@Wang2024HowTS], which I002 tuned, and in [@Fang2026Do] a step-size ramp that halved the switch-offs of units did not
delay the fall, so fewer switch-offs need not mean no collapse. Parametric or leaky activations and the recycling of dormant units
[@Sokar2023TheDN; @Dohare2023MaintainingPI] act after the units have died; a leaky ReLU did not stop units from going
dormant [@Sokar2023TheDN], and a non-saturating activation leaves the shift of the pre-activations in place
[@Lyle2024DisentanglingTC]. Decay on the biases is kept as a hypothesis for the 120-epoch recipe, where the units left
dead after a recovery sit behind biases below −10 (Section 1). SELU networks [@Klambauer2017SelfNormalizingNN]
saturate for large negative inputs as SiLU does, and adaptive gradient clipping [@Brock2021HighPerformanceLI] has SGD
evidence only. RMSNorm rescales without re-centring [@Zhang2019RootMS], so a layer pushed below zero stays there,
and TabM's ensembling roughly halves the share of dead units (0.29 ± 0.17 at k = 1 against 0.14 ± 0.09 at k = 32,
averaged over its data sets) with k forward passes per input, which parallel hardware can run in less than k times
the time of one network [@Gorishniy2024TabMAT].

## 3. Experiments
<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E023](../../memory/experiments/E023-i003-screen-controls-three-collapses-rep.md) | I003 screen controls: three collapses replayed with step-le… | screening | completed | supported | 4 runs | `queue/q012-i003-screen.yaml` | Training is deterministic on this machine: replays of three collapses (E015 s2, E020 s3, E022 s7) under the current code, with step-level diagnostics on, reproduce every training record and validation evaluation of the… |
| [E024](../../memory/experiments/E024-layernorm-before-the-activation-against.md) | LayerNorm before the activation against the collapse to a c… | screening | completed | supported | 9 runs | `queue/q012-i003-screen.yaml` | LayerNorm between each hidden layer's linear map and its SiLU (model.norm: layer) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs with dropout 0.1 (bed A; control E015, 3 of 3 c… |
| [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md) | BatchNorm before the activation against the collapse to a c… | screening | completed | supported | 9 runs | `queue/q012-i003-screen.yaml` | BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs with dropout 0.1 (bed A; control E015, 3 of 3 c… |
| [E026](../../memory/experiments/E026-adam-beta2-0-95-instead-of-0-999-against.md) | Adam beta2 0.95 instead of 0.999 against the collapse to a… | screening | completed | inconclusive | 9 runs | `queue/q012-i003-screen.yaml` | AdamW with beta2 0.95 instead of 0.999 (optim.betas: [0.9, 0.95]) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or wit… |
| [E027](../../memory/experiments/E027-layernorm-with-residual-connections-at-d.md) | LayerNorm with residual connections at depth 8 against the… | screening | completed | supported | 3 runs | `queue/q012-i003-screen.yaml` | At depth 8 (8x512, lr 2e-3, weight decay 1e-4; bed B), LayerNorm before each SiLU with identity shortcuts around hidden layers 2-8 (model.norm: layer, model.residual: true) prevents the collapse: none of 3 seeds collaps… |
| [E028](../../memory/experiments/E028-final-model-of-i003-i002-s-final-configu.md) | Final model of I003: I002's final configuration with BatchN… | final | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | I002's final configuration (E022: 5x512 SiLU MLP, AdamW lr 4e-3, weight decay 2e-2, batch 1024, cosine over 120 epochs) with BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch, E025) trains… |
| [E029](../../memory/experiments/E029-batchnorm-at-weight-decay-4e-2-instead-o.md) | BatchNorm at weight decay 4e-2 instead of 2e-2 in I003's fi… | confirmation | completed | supported | 5 runs | `queue/q013-i003-final.yaml` | With BatchNorm before each SiLU, AdamW weight decay 4e-2 instead of 2e-2 in I003's final configuration (E028: 5x512, lr 4e-3, batch 1024, cosine over 120 epochs, seeds 4-8) raises the validation AUC of the checkpoint E0… |
| [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md) (baseline) | Final model of I002: weight decay 2e-2 at 120 epochs, five… | final | completed | supported | 5 runs | `queue/q011-i002-final.yaml` | Weight decay 2e-2 trained for 120 epochs (E019's configuration), retrained with five fresh seeds, keeps its I002 gain: the five-seed mean final-weights val BCE lies more than two of the control's seed SDs below E011's (… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

The screen tests the three fixes ranked first in Section 2 on four test beds, configurations whose behaviour the
runs of Section 1 already establish, with 3 seeds per arm and 40 epochs per run. Three beds have collapsed in every
seed run so far: dropout 0.1 on every hidden layer of the 5x512 network at learning rate 4e-3 (bed A), 8 hidden
layers of 512 at learning rate 2e-3 (bed B) and weight decay 4e-2 (bed C). The fourth, weight decay 2e-2 (bed D), is
I002's final configuration at 40 instead of 120 epochs; it has not collapsed in 3 seeds and measures what each fix
costs in val AUC. LayerNorm (E024), BatchNorm (E025) and Adam β2 0.95 (E026) run on beds A, C and D, and LayerNorm
with residual connections (E027) on bed B. Each arm changes only its fix's configuration keys.

| Bed | Configuration (SiLU, AdamW, batch 1024, cosine schedule) | Control: existing runs | Arms, 3 seeds each |
| :-- | :-- | :-- | :-- |
| A | 5x512, dropout 0.1, lr 4e-3, weight decay 1e-4 | E015 s1-3: 3 of 3 collapse, none recovers; auc_fall_max 0.3121-0.3433 | E024, E025, E026 |
| B | 8x512, lr 2e-3, weight decay 1e-4 | E008 s1-2: 2 of 2 collapse; 0.3109-0.3547; a third seed in E023 | E027 |
| C | 5x512, lr 4e-3, weight decay 4e-2 | E020 s1-3: 3 of 3 collapse, all recover; 0.0215, 0.3318, 0.3709 | E024, E025, E026 |
| D | 5x512, lr 4e-3, weight decay 2e-2 | E014 s1-3: no collapse; 0.0013-0.0031; final val AUC 0.88374 ± 0.00038 | E024, E025, E026 |

The controls are the existing runs. They serve as exact controls because training on this machine is deterministic
for a configuration and a seed (Section 1), and the arms of one seed also share the initialization of the linear layers
and the order of the training rows. Three replays under the current code test this (E023): seed 2 of bed A's control,
seed 3 of bed C's, and seed 7 of I002's final model. Seed 7's val AUC fell from 0.8675 after epoch 39 to 0.7756 after
epoch 40 and 0.5046 after epoch 41. The training log records the mean loss of every 2,000 steps from the start of an
epoch, which leaves the last 1,765 of an epoch's 9,765 steps unrecorded, and seed 7's loss rose within that gap: 0.4522
in the last record of epoch 40, a val loss of 0.6002 after it, and 0.6841 in the first record of epoch 41. If any
training record or validation evaluation of a replay differs from its original's, the controls are rerun before any
rule is applied. The replays and the third seed of bed B log every step's batch loss and each parameter tensor's update
RMS: the root mean square of the gradient divided by the square root of AdamW's second moment, with StableAdamW's guard
against division by zero [@Wortsman2023StableAL]. Every 250 steps they also log the share of dead units in each hidden
layer on the first 20,000 validation rows.

The rules were fixed in the experiment records before any run. A seed fails if it collapses, with val AUC below 0.6
after epoch 1 or a 2,000-step running training BCE at or above 0.68, or if its auc_fall_max reaches 0.05. In each
collapse bed a fix is supported if none of its 3 seeds fails, refuted if 2 or 3 fail and inconclusive if 1 fails. On
bed D no seed may fail, and the 3-seed mean val AUC of the final weights must reach 0.88336, E014's mean (0.88374)
less one seed standard deviation (0.00038). A fix is supported when it passes beds A, C and D, and refuted when it is
refuted in both collapse beds or fails bed D. Among supported fixes the lowest mean auc_fall_max wins; differences
below 0.005 count as ties, decided by bed D's val AUC, and if a normalization and β2 0.95 both pass, their combination
is the candidate for the final model. LayerNorm with residual connections is judged on bed B alone and does not enter
the final model, which keeps I002's five hidden layers.

The replays decide whether update clipping, a larger ε and gradient clipping (Section 2, ranks 4-6) are screened next.
In each replayed collapse the onset of the loss rise is found in two stages. The first finds, within the 20,000 steps
before the collapse is first recorded, the first four consecutive 25-step windows of which at least two have a mean
loss more than 3.2 standard deviations above the mean of the 400 windows before them. The second searches the first
such window and the one before it for the first step whose batch loss lies more than 3.2 standard deviations above
the mean of the 10,000 before it and is followed within 9 steps by another such step; that step is the onset.
Requiring two windows, and two steps, keeps noise out: a single normal window mean crosses a 3.2-SD bar with
probability 0.00069, about 11 times in a 40-epoch run. A collapse shows a precursor if
some weight matrix's update RMS reaches 2.3 at one of the 8 steps before the onset; a spike at the onset or after it
may be a consequence of the loss rise rather than its cause. A collapse counts if fewer than one in ten 8-step
stretches from epoch 2 up to 1,000 steps before the onset contains such a spike. The three fixes are screened next if
at least 2 replayed collapses count and at least 2 of those show a precursor; an update RMS unrelated to the loss
would produce this with probability at most 0.028. The thresholds 2.3 and 3.2, the requirement of more than one
deviation in an interval of 10 steps (read here as a second deviation within the 9 steps after the first) and the lead
of 1 to 8 steps are those of [@Wortsman2023StableAL]. The paper applies 3.2 to each step's loss, as the second stage
does; the first stage applies it to 25-step means. In the paper only the input layer's update RMS predicted the loss
spikes, so the first hidden layer is also reported on its own. This rule replaced, before any run, a first
version at the resolution of 25-step windows that a smoke run showed could not be met: late in a 6,000-step run on the
CPU, 1 to 3 windows per 1,000 steps had a weight matrix at an update RMS of 2.3 or more, where the first version
required fewer than 0.2 per 1,000 steps before the onset.

The screen is one queue, q012, of 34 runs on the full training data, about 19.3 hours alone on the GPU (17 to 22
hours; LayerNorm, BatchNorm and the diagnostics are budgeted at 25% more time per step, measured so far only on the
CPU). It runs bed C, then D, A and B; each collapse bed's replay or new control seed runs before its arms, the arms
run seed by seed so that a queue stopped early leaves every arm with the same seeds, and the 120-epoch replay of
I002's final model runs last. A check that the diagnostics leave training on the GPU bit-identical runs first, and the
queue does not start if it fails.

## 4. Results
<!-- labmind:begin results -->
The results are grouped by stage (screening, confirmation, and final model). Each part compares that stage's configurations with its baseline.

### Screening

The baseline is E023a (I003 screen controls: three collapses replayed with step-level diagnostics, and…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_auc_fall_max` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_auc_fall_max | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E023a (baseline) | I003 screen controls: three collapses replayed… | 1 completed | 0.8729 | – | 0.3709 | – | 40 | 33m10s |
| E023b | I003 screen controls: three collapses replayed… | 1 completed | 0.8439 | -0.0290 (one seed, no test) | -0.0158 | -0.3867 (one seed, no test) | 40 | 30m36s |
| E023c | I003 screen controls: three collapses replayed… | 1 completed | 0.8602 | -0.0127 (one seed, no test) | -0.0042 | -0.3751 (one seed, no test) | 40 | 58m29s |
| E023d | I003 screen controls: three collapses replayed… | 1 completed | 0.8874 | +0.0145 (one seed, no test) | 0.2710 | -0.0999 (one seed, no test) | 120 | 1h35m |
| E024a | LayerNorm before the activation against the col… | 3 completed | 0.8789 ± 0.0006 | +0.0060 (one seed, no test) | 0.0001 ± 0.0001 | -0.3708 (one seed, no test) | 40 | 36m37s |
| E024b | LayerNorm before the activation against the col… | 3 completed | 0.8816 ± 0.0021 | +0.0088 (one seed, no test) | 0.0038 ± 0.0023 | -0.3671 (one seed, no test) | 40 | 31m30s |
| E024c | LayerNorm before the activation against the col… | 3 completed | 0.8842 ± 0.0005 | +0.0113 (one seed, no test) | 0.0033 ± 0.0007 | -0.3676 (one seed, no test) | 40 | 30m33s |
| E025a | BatchNorm before the activation against the col… | 3 completed | 0.8812 ± 0.0002 | +0.0083 (one seed, no test) | 3.00e-05 ± 6.8e-06 | -0.3709 (one seed, no test) | 40 | 36m30s |
| E025b | BatchNorm before the activation against the col… | 3 completed | 0.8934 ± 0.0002 | +0.0206 (one seed, no test) | 0.0002 ± 0.0002 | -0.3707 (one seed, no test) | 40 | 29m57s |
| E025c | BatchNorm before the activation against the col… | 3 completed | 0.8913 ± 0.0002 | +0.0184 (one seed, no test) | 0.0002 ± 0.0001 | -0.3707 (one seed, no test) | 40 | 29m10s |
| E026a | Adam beta2 0.95 instead of 0.999 against the co… | 3 completed | 0.8375 ± 0.0019 | -0.0354 (one seed, no test) | -0.0061 ± 0.0028 | -0.3770 (one seed, no test) | 40 | 25m23s |
| E026b | Adam beta2 0.95 instead of 0.999 against the co… | 3 completed | 0.8801 ± 0.0016 | +0.0072 (one seed, no test) | 0.0037 ± 0.0008 | -0.3672 (one seed, no test) | 40 | 24m26s |
| E026c | Adam beta2 0.95 instead of 0.999 against the co… | 3 completed | 0.8834 ± 0.0017 | +0.0105 (one seed, no test) | 0.0026 ± 0.0003 | -0.3683 (one seed, no test) | 40 | 23m54s |
| E027 | LayerNorm with residual connections at depth 8… | 3 completed | 0.8752 ± 0.0014 | +0.0023 (one seed, no test) | 0.0003 ± 0.0003 | -0.3706 (one seed, no test) | 40 | 55m22s |

The configurations differ in these config keys:

| Configuration | `model.widths` | `model.norm` | `model.dropout` | `model.residual` | `optim.lr` | `optim.weight_decay` | `optim.betas` | `train.max_epochs` | `train.early_stopping.min_epochs` | `train.ema_windows_epochs` |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| E023a | `[512, 512, 512, 512, 512]` | `none` | `0` | `False` | `0.004` | `0.04` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E023b | `[512, 512, 512, 512, 512]` | `none` | `0.1` | `False` | `0.004` | `0.0001` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E023c | `[512, 512, 512, 512, 512, 512, 512,…` | `none` | `0` | `False` | `0.002` | `0.0001` | `[0.9, 0.999]` | `40` | `40` | `None` |
| E023d | `[512, 512, 512, 512, 512]` | `none` | `0` | `False` | `0.004` | `0.02` | `[0.9, 0.999]` | `120` | `120` | `[1, 5]` |
| E024a | `[512, 512, 512, 512, 512]` | `layer` | `0.1` | `False` | `0.004` | `0.0001` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E024b | `[512, 512, 512, 512, 512]` | `layer` | `0` | `False` | `0.004` | `0.04` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E024c | `[512, 512, 512, 512, 512]` | `layer` | `0` | `False` | `0.004` | `0.02` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E025a | `[512, 512, 512, 512, 512]` | `batch` | `0.1` | `False` | `0.004` | `0.0001` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E025b | `[512, 512, 512, 512, 512]` | `batch` | `0` | `False` | `0.004` | `0.04` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E025c | `[512, 512, 512, 512, 512]` | `batch` | `0` | `False` | `0.004` | `0.02` | `[0.9, 0.999]` | `40` | `40` | `[1, 5]` |
| E026a | `[512, 512, 512, 512, 512]` | `none` | `0.1` | `False` | `0.004` | `0.0001` | `[0.9, 0.95]` | `40` | `40` | `[1, 5]` |
| E026b | `[512, 512, 512, 512, 512]` | `none` | `0` | `False` | `0.004` | `0.04` | `[0.9, 0.95]` | `40` | `40` | `[1, 5]` |
| E026c | `[512, 512, 512, 512, 512]` | `none` | `0` | `False` | `0.004` | `0.02` | `[0.9, 0.95]` | `40` | `40` | `[1, 5]` |
| E027 | `[512, 512, 512, 512, 512, 512, 512,…` | `layer` | `0` | `True` | `0.002` | `0.0001` | `[0.9, 0.999]` | `40` | `40` | `None` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); 5 more configuration(s) left out to keep the chart readable: E025c BatchNorm before the activati…, E026a Adam beta2 0.95 instead of 0.…, E026b Adam beta2 0.95 instead of 0.…, E026c Adam beta2 0.95 instead of 0.…, E027 LayerNorm with residual conne…. [PDF](figures/screening-auc-curves.pdf)

![Screening: val_auc_fall_max by epoch](figures/screening-auc_fall_max-curves.png)

Screening: `val_auc_fall_max` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist); 5 more configuration(s) left out to keep the chart readable: E025c BatchNorm before the activati…, E026a Adam beta2 0.95 instead of 0.…, E026b Adam beta2 0.95 instead of 0.…, E026c Adam beta2 0.95 instead of 0.…, E027 LayerNorm with residual conne…. [PDF](figures/screening-auc_fall_max-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` and `val_auc_fall_max` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).

### Confirmation

The baseline is E028 (Final model of I003: I002's final configuration with BatchNorm before each SiLU…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_auc_fall_max` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_auc_fall_max | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E028 (baseline) | Final model of I003: I002's final configuration… | 5 completed | 0.8916 ± 0.0002 | – | 0.0014 ± 0.0003 | – | 120 | 1h36m |
| E029 | BatchNorm at weight decay 4e-2 instead of 2e-2… | 5 completed | 0.8932 ± 0.0002 | +0.0017 (p < 0.001) | 0.0051 ± 0.0021 | +0.0037 (p = 0.017) | 120 | 1h34m |

E029 differs from the baseline E028 in `optim.weight_decay` (`0.04` instead of `0.02`).

![Confirmation: val_auc by epoch](figures/confirmation-auc-curves.png)

Confirmation: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/confirmation-auc-curves.pdf)

![Confirmation: val_auc_fall_max by epoch](figures/confirmation-auc_fall_max-curves.png)

Confirmation: `val_auc_fall_max` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/confirmation-auc_fall_max-curves.pdf)

![Confirmation: comparison of configurations](figures/confirmation-comparison.png)

Confirmation: `val_auc` and `val_auc_fall_max` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/confirmation-comparison.pdf)

The table is also available as [CSV](tables/confirmation.csv), [Markdown](tables/confirmation.md) and [LaTeX](tables/confirmation.tex).

### Final model

The baseline is E022 (Final model of I002: weight decay 2e-2 at 120 epochs, five fresh seeds, pre-reg…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps; `val_auc_fall_max` is read at that same checkpoint. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | val_auc_fall_max | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: |
| E022 (baseline) | Final model of I002: weight decay 2e-2 at 120 e… | 5 completed | 0.8882 ± 0.0008 | – | – | – | 120 | 1h17m |
| E028 | Final model of I003: I002's final configuration… | 5 completed | 0.8916 ± 0.0002 | +0.0034 (p < 0.001) | 0.0014 ± 0.0003 | – | 120 | 1h36m |

E028 differs from the baseline E022 in `model.norm` (`batch` instead of `none`).

![Final model: val_auc by epoch](figures/final-auc-curves.png)

Final model: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-auc-curves.pdf)

![Final model: val_auc_fall_max by epoch](figures/final-auc_fall_max-curves.png)

Final model: `val_auc_fall_max` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/final-auc_fall_max-curves.pdf)

![Final model: comparison of configurations](figures/final-comparison.png)

Final model: `val_auc` and `val_auc_fall_max` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/final-comparison.pdf)

The table is also available as [CSV](tables/final.csv), [Markdown](tables/final.md) and [LaTeX](tables/final.tex).
<!-- labmind:end results -->

### Registered readouts

The table and curves generated above read each run at the epoch of its best val AUC, the reporting tool's default
(I004), and compare every configuration with one replay. For a run that collapses after an early peak that reading
comes before the collapse, and the auc_fall_max read there is a running maximum of falls that had not yet happened
(negative where the val AUC had only risen). The rules of this screen read each run's whole history and its final
weights instead, through `analysis/i003_screen_readout.py`, which was written and tested on fake runs before the screen
ran; independent code (`analysis/i003_screen_diagnosis.py`, section 0) and the rigor review reproduced its deciding
numbers. Every number below comes from these two scripts, the run files they read, or the records E023-E027.
The generated Confirmation and Final model parts read E028, E029 and E022 the same way, at each run's best live val
AUC, which is neither the final weights nor the checkpoint the final model keeps; the registered readings of the final
model, on validation and on test, are in section 5.

The controls stand (E023, rule 1). The three replays reproduce their originals exactly: all 160 training records and
40 validation evaluations of E015's seed 2 and of E020's seed 3, all 480 records and 120 evaluations of E022's seed 7,
and every EMA readout the originals logged (40, 104 and 480 values). The other nine control runs were not replayed.
Their validity rests on the code path: E014 ran on the same commit as E015, E020's other seeds on the commit of its
replayed seed, and E008 on a commit whose run of the lr-4e-3 recipe (E007) equals that of E015's commit (E011) bit for
bit.

| Bed | Control: seeds failed; auc_fall_max | LayerNorm (E024) | BatchNorm (E025) | β2 0.95 (E026) |
| :-- | :-- | :-- | :-- | :-- |
| A: dropout 0.1, weight decay 1e-4 | E015: 3 of 3; 0.3121-0.3433 | 0 of 3; 0.00002-0.00017 | 0 of 3; 0.00003-0.00006 | 3 of 3; 0.2547-0.3027 |
| C: weight decay 4e-2 | E020: 3 of 3; 0.0215-0.3709 | 0 of 3; 0.0012-0.0057 | 0 of 3; 0.00047-0.00068 | 0 of 3; 0.0030-0.0046 |
| D: weight decay 2e-2 | E014: 0 of 3; 0.0013-0.0031 | 0 of 3; 0.0025-0.0038 | 0 of 3; 0.00076-0.00106 | 0 of 3; 0.0023-0.0029 |
| D: final val AUC, mean ± SD | 0.88374 ± 0.00038 (bar 0.88336) | 0.88418 ± 0.00051 | 0.88671 ± 0.00035 | 0.88340 ± 0.00169 |
| D: paired difference with E014 (95% CI) | | +0.00044 (−0.00059 to +0.00146) | +0.00296 (+0.00135 to +0.00458) | −0.00034 (−0.00469 to +0.00400) |
| Verdict | | supported | supported | inconclusive |

Both normalizations pass every bed. With LayerNorm or BatchNorm before each SiLU, none of the 6 seeds of beds A and C
fails, where all 6 control seeds did (Fisher's exact test, one-sided p = 0.0011 for each arm; 0.05 within one bed). In
every BatchNorm seed of these beds the val AUC stays above 0.854 and the running training BCE at or below 0.4896 after
epoch 1. On bed D, LayerNorm's final weights show no detectable change against E014's on the same seeds, and
BatchNorm's are higher (paired t p = 0.016); both clear the bar of 0.88336. The rule chooses between the two by their
mean auc_fall_max over the 6 collapse-bed seeds, 0.00194 for LayerNorm and 0.00029 for BatchNorm. The difference,
0.00165, lies below the tie margin of 0.005, so the higher bed-D val AUC decides, and BatchNorm is the screen's fix.
BatchNorm's final weights are also above LayerNorm's in each bed (paired, +0.00228 on A, +0.01006 on C and +0.00253 on
D; p = 0.011-0.014).

![Live val AUC per epoch on the four test beds](figures/i003-screen-curves.png)

Live val AUC after each of the 40 epochs on the four test beds (columns), every seed of the control (grey) and of each
arm (colours). Top row: the full range, with the collapse threshold 0.6 dotted; bottom row: 0.84-0.90. The controls
are E015 (bed A), E020 (C), E014 (D), and E008's seeds 1-2 with E023's seed 3 (B); bed B also shows the 5-layer
network at the same learning rate (E006, dashed). Made by `analysis/i003_screen_figures.py`.
[PDF](figures/i003-screen-curves.pdf)

β2 0.95 (E026) splits by trigger. With dropout all three seeds collapse, earlier than their controls in every seed
pair: the val AUC is below 0.6 from epoch 4 against epochs 7, 5 and 7, and the running training BCE first reaches 0.68
at steps 33,295, 35,295 and 33,295 against 62,590, 47,060 and 62,590. At weight decay 4e-2 no seed fails, where all
three controls did. By the rule the arm is inconclusive: refuted with dropout, supported with weight decay 4e-2. Its
bed-D mean clears the bar by 0.00004 with a seed standard deviation of 0.00169, which says nothing about its cost.
No optimizer arm is supported, so BatchNorm alone goes into the final model (section 5).

At depth 8 (bed B), LayerNorm with shortcuts (E027) leaves 0 of 3 seeds failing (auc_fall_max 0.00124-0.00151) where
all three control seeds collapsed (0.3109-0.3602), the third of them in E023 (val AUC 0.5 from epoch 5); one-sided p =
0.05, the smallest p that 3 seeds against 3 can give. The arm changes the norm and the shortcuts together, so the
result belongs to neither alone, and it shows no collapse rather than a usable deeper network: the final val AUC,
0.86104-0.86243, lies below that of the 5-layer network at the same learning rate (E006: 0.86403, 0.86494), after a
peak of 0.87365-0.87649 at epochs 13-15.

![auc_fall_max per seed, by bed and arm](figures/i003-screen-auc-fall.png)

auc_fall_max (log scale) of every seed of each control and arm, by bed; filled markers fail (a collapse, or a fall of
0.05 or more), open markers pass; the dotted line marks 0.05. Made by `analysis/i003_screen_figures.py`.
[PDF](figures/i003-screen-auc-fall.pdf)

Rule 2 of E023 keeps update clipping, a larger ε and gradient-norm clipping (section 2, ranks 4-6) set aside. All three
replayed collapses count, with chance rates p = 0.0817, 0.0303 and 0.0385, and none has a precursor: no weight matrix
reaches an update RMS of 2.3 in the 8 steps before the onset. The verdict is narrower than evidence against those
fixes. In every replay the update RMS spikes on the step of the loss spike itself, which the rule excludes because the
spike may follow from the loss: 15.20 in the output layer and 10.22 in the first hidden layer of E015's seed 2,
15.17-28.33 in all six weight matrices of E020's seed 3, and 6.23-22.40 at each collapse batch of E022's seed 7.
Capping those updates could still change the outcome; the replays show only that no update spike announced the loss.

Two onsets found by the rule are not those of the collapses. In E022's seed 7, the first group in the 20,000-step
look-back is lifted by a single batch at step 380,233 (batch BCE 0.7607), and epoch 39 afterwards was the run's best so
far (val AUC 0.86750). The collapse itself is six batches in the unlogged end of epoch 40, steps 390,054-390,407, with
batch BCE from 0.5887 to 416.6. Anchored there, the onset step is 390,201 (p = 0.0384) with no precursor, and no
collapse batch has an update RMS of 2.3 or more in the 8 steps before it (the largest is 2.25). In E015's seed 2, later
onsets inside its 18,188-step drift give at most one counted precursor. No choice of onset reaches the 2 collapses with
a precursor that the rule requires. The depth-8 seed 3, reported but not counted, is the one collapse in which update
spikes precede the loss, as [@Wortsman2023StableAL] found for the input layer of their vision transformers; here it is
the output layer. Its rule-2 onset also precedes its collapse, but before the collapse proper, at step 40,580, the
output layer's update RMS reached 2.3 at 19 of the 30 preceding steps (up to 18.60) while every batch loss stayed
within its bar.

![Batch loss and update RMS at single steps around each collapse](figures/i003-screen-steps.png)

Batch BCE (top) and update RMS (bottom; orange the largest over the weight matrices, blue the first hidden layer), both
on log scales, at single steps around the onset (dotted vertical line) of each replayed collapse, with the 8 steps
before it shaded. The dashed line is the onset bar (mean + 3.2 SD of the 10,000 batch losses before the step), the
dotted horizontal line the spike bound 2.3. Panels 1-3: the onsets rule 2 found; panel 4: E022's seed 7 at its jump in
the unlogged end of epoch 40, marked at the first collapse batch (step 390,054); panel 5: the depth-8 seed 3 at its
collapse proper (step 40,580). Made by `analysis/i003_screen_figures.py`. [PDF](figures/i003-screen-steps.pdf)

The step-level records also show the order of events, descriptively. The layers die after the loss spikes: 99.4% of
hidden layer 5 of E020's seed 3 is dead at the probe 133 steps after its onset batch, and no replay ever had half of
hidden layer 1 dead. In E022's seed 7, 13 of the 20 batches whose loss lay more than 10 standard deviations above its
bar contain one of the epoch's most extreme input rows (binomial p = 3.9e-9 against the expected 10%), against 0 of 7
in each of the other two replays; a trigger in the data for that run is a hypothesis this screen does not test. In
the normalized arms no unit is dead by this issue's criterion, but weight decay switches units off in another way:
their norm gain goes to near 0 (absolute value below 1e-3). With BatchNorm this holds for 57-58% of hidden layer 1 and
63-77% of layer 5 at weight decay 4e-2, and 47-49% and 42-49% at 2e-2 (LayerNorm: 20-45% and 71-84%). In layers 1-4 such
BatchNorm units sit at SiLU's minimum and pass on a constant, which the next BatchNorm removes, so their weights receive
no gradient. Whether this costs accuracy was not measured.

Two properties of the BatchNorm arm bear on the final model. Its val AUC declines late in the anneal: on bed D it peaks
at epoch 30 (mean 0.89128) and loses 0.0042-0.0048 by epoch 40 while the val BCE rises, and at the final weights the
val BCE lies +0.0798 to +0.0857 above the training BCE measured at the same weights, 3.1-3.4 times E014's gap; on bed C
it loses 0.0017-0.0019 after epochs 35-36. auc_fall_max, a one-epoch measure, registers neither decline, and LayerNorm
shows none (best epochs 38-40). Its logged EMA readouts are also wrong, because the code evaluates the averaged
weights with the running statistics of the live network: at the end of bed C the 5-epoch EMA reads val AUC
0.68858-0.70287, and 0.89630-0.89661 once the statistics are recomputed for the averaged weights (post hoc). The final
model re-estimates them at every readout (section 5).

One observation was not registered. At weight decay 4e-2 BatchNorm's final weights reach val AUC 0.89197, 0.89163 and
0.89144, the highest of any 40-epoch run of the modern recipe so far and above the final weights of every 120-epoch
run (E019: 0.88875 ± 0.00183; E022: 0.88775 ± 0.00059). It is a validation number from 3 seeds, the best of the
screen's 10 arm configurations, at a weight decay chosen to make the unnormalized network collapse rather than tuned
for BatchNorm. It motivates E029 (section 5).

The rigor review of 2026-12-16 accepted all eight claims of this section, seven of them with caveats, after
recomputing every deciding number from the run files with its own code. The caveats bound what the screen shows. The
fixes were tested at depth 5 (LayerNorm with shortcuts at depth 8) with SiLU, AdamW at lr 4e-3 (2e-3 at depth 8), batch
1024 and 40 epochs on the full training set, with 3 seeds per bed. Bed D measures what a fix costs, not what it
prevents, since its controls never collapsed; nothing here shows prevention at weight decay 2e-2 over 120 epochs,
where E022's seed 7 collapsed. That normalization works by keeping pre-activations centred is consistent with
section 1's diagnosis but not shown, since the arms ran without step-level diagnostics. Rule 2's verdict leaves update
clipping untested, not refuted.

## 5. Best fix and final model
BatchNorm before each SiLU (E025) is the chosen fix. Of the screen's arms, LayerNorm and BatchNorm passed their rules.
Their mean auc_fall_max over the six seeds of the collapse beds, 0.00194 and 0.00029, differ by less than the 0.005
that the screen's rule counts as a tie, and the tie-break fixed before the runs, the val AUC at weight decay 2e-2,
chose BatchNorm (0.88671 against 0.88418). β2 0.95 did not pass, so no combination of fixes enters.

The final model, E028, is I002's final configuration (E022: a 5x512 SiLU MLP trained with AdamW at lr 4e-3, weight decay
2e-2 and batch 1024, with a cosine schedule over 120 epochs of the 10 million training rows) with BatchNorm between each
hidden layer's linear map and its SiLU, at full fidelity, with E022's seeds 4 to 8. BatchNorm draws no random numbers,
so each seed starts from E022's initialization of the linear layers and sees E022's order of training rows (checked for
seeds 1 to 3), and the comparison with E022 is paired by seed. Seed 7, whose E022 run collapsed after epoch 40, also
runs with the step-level diagnostics of section 3. Weight decay stays at 2e-2 so that BatchNorm is the only change from
E022. In the screen BatchNorm ended higher at weight decay 4e-2 than at 2e-2 on seeds 1 to 3 (section 4), an observation
that no rule registered, and its late decline set in after epochs 35 to 36 instead of 30. In language-model pre-training
at a fixed learning rate of 3e-3, separate runs of eight lengths from 1 to 128 epochs, each annealed to zero, reached
their lowest validation loss at 16 epochs with weight decay 1.6 against 8 epochs with 0.1, and the heavier decay ended
lower at every run length (read off the paper's figure) [@Kim2025PretrainingUI, App. F.2]. That compares runs of
different lengths, not the decline within one run, and does not say which decay ends higher here at 120 epochs. E029
measures it: BatchNorm at 4e-2 with the same seeds and length, compared with E028 on validation only, with no test
evaluation registered.

One change to the code comes with it. E022 keeps a weight EMA, an exponential moving average of the weights over
training, at its best val AUC, and the code read such an average with the BatchNorm statistics of the live network.
This made the logged EMA readouts of the screen's BatchNorm runs wrong (section 4; issue
I005-batchnorm-ema-readouts-use-live-statistics). Averaged weights need statistics of their own: stochastic weight
averaging runs "one additional pass over the data" to compute them [@Izmailov2018Averaging, Sec. SWA Algorithm], and a
study of weight EMAs recomputes them once after training [@MoralesBrotons2024Exponential, Sec. Experimental Setup].
E028 re-estimates them before every EMA readout and before every EMA checkpoint is written, as cumulative averages over
a fixed set of 262,144 training rows drawn with a generator of its own, in batches of 1,024. The live network and its
training are unchanged.

E028's rules were fixed on 2026-12-16 before any run (E028, Decision rules). Rule 1 applies the screen's definition of
a failure to the five seeds: supported if none fails, inconclusive if one does, refuted if two or more do. E022 failed
in two of the same seeds (seed 7 collapsed; seed 8 fell by 0.0760 at epoch 33), and 2 of the 8 runs of E019 and E022
at 120 epochs failed. At that rate five seeds without a failure would occur with probability 0.24 if BatchNorm did
nothing, so rule 1 checks that BatchNorm brings no failure of its own over 120 epochs; the evidence that it prevents
the collapse is the screen's. Rule 2 requires the kept checkpoint's five-seed mean val AUC to be at least 0.88959,
E022's mean at its registered checkpoint minus one seed standard deviation. Rule 3, E022's rule for the checkpoint,
keeps the EMA at its best val AUC if it exceeds the final weights by at least 0.001 in every seed and by more than
0.002 on the mean, and the final weights otherwise. I003 is resolved for this configuration if rules 1 and 2 pass and
mitigated if rule 1 is inconclusive; otherwise the study returns to step 4 with LayerNorm.

The test evaluation was registered with the rules (E028, Test part): once the validation readout was committed, the
five runs were to be evaluated once on the test split at the checkpoint that rule 3 keeps, and compared with E022 on the
same seeds by a paired t-test, and by a one-sample t-test with the 0.893 that Suppl. Table 3 gives for "DN 6 layers" on
the complete features (five hidden layers of 300 in our count), without a spread or a run count [@Baldi2014Searching].
The queue q013 was budgeted at 94 to 99 minutes per run alone on the GPU (111 to 121 minutes for seed 7 with the
diagnostics): 1.215 to 1.228 times E022's 4,574 to 4,744 seconds, the cost of BatchNorm in the screen's beds C and D,
plus the re-estimations.

### Final model on validation and test
q013 ran alone on the GPU on 2026-12-17, from 00:59 to 16:52 UTC, after the GPU check of the new code had passed. All
ten runs completed 120 epochs without a resume. E028's runs took 1.49 to 1.53 active hours each, and seed 7 with the
diagnostics 1.98; the 240 re-estimations of a run took 77.5 to 88.1 seconds in all. The registered readout
(`analysis/i003_final_readout.py`) applied the rules to validation files only, and its output, with the rigor review's
amendments, was committed before the test evaluation (E028, Results).

No seed of E028 failed, so rule 1 is supported. auc_fall_max lies between 0.00110 and 0.00185, and after epoch 1 the
val AUC never fell below 0.8569 nor did a running training BCE record exceed 0.4833. With the same initializations and
order of training rows, E022 failed in seeds 7 and 8 (auc_fall_max 0.2710 and 0.0760). Seed 7 went through the steps on
which E022's seed 7 collapsed (388,836 to 392,600) with a highest batch BCE of 0.4892, against 416.6 in E023's replay of
E022, a largest gradient norm over 25-step windows of 0.249 against 2,356, and no dead unit at any of the 15 probes,
where the replay's last probe found 46% of hidden layer 3, 92% of layer 4 and 99.6% of layer 5 dead. Update RMS values
of 2.3 or more still occurred, at 49 of these 3,765 steps (65 in the replay), without any rise of the loss.

Rule 3 kept the 1-epoch EMA at its best val AUC in every seed, at epoch 70 (seeds 4, 5, 6 and 8) or 75 (seed 7), where
it read 0.01725 to 0.01859 above the final weights. Its five-seed mean val AUC, 0.89878 ± 0.00013, clears rule 2's bar
of 0.88959, and paired by seed it lies 0.00740 above E022's kept EMA (95% CI +0.00519 to +0.00960; reported beside rule
2, not decisive). I003 is therefore resolved for its final configuration: a 5x512 SiLU MLP with BatchNorm before each
SiLU, trained by AdamW at lr 4e-3 and weight decay 2e-2 with batch 1024 for 120 epochs. The prediction placed the kept
EMA between 0.889 and 0.897; it ended above that range. Re-estimated on training rows the run never used for them (two
draws of 262,144 rows and one of 2,097,152), the statistics of the kept checkpoints move their val AUC by at most
0.000013, so the result does not depend on the rows drawn (issue I005). The optimism measure registered with rule 3, a
quartic fit to the EMA's val AUC over epochs 61 to 120, puts its maximum at the window's lower edge in every seed,
because the EMA peaks 9 to 14 epochs into the window, so it does not measure optimism here; fits centred on each peak
give between −0.000013 and +0.000037 per seed (post hoc, rigor review).

![Validation AUC by epoch of the final model](figures/i003-final-curves.png)

Validation AUC by epoch for I003's final model (E028: BatchNorm before each SiLU, weight decay 2e-2, blue), the same
configuration at weight decay 4e-2 (E029, orange) and I002's final model without normalization (E022, grey), seeds 4
to 8 each, 120-epoch cosine schedule. Left: live weights; middle: 1-epoch weight EMA; right: 5-epoch weight EMA, each
EMA read with BatchNorm statistics re-estimated for its weights. Lines are means over seeds and bands ± 1 standard
deviation; markers give each seed's best epoch for that readout (open: live weights; filled: EMA; the filled markers
of the middle panel are the kept checkpoints). The grey band's spike near epoch 41 is the collapse and recovery of
E022's seed 7. The y axis is cut at 0.870. Made by `analysis/i003_final_diagnosis.py`, section 6.
[PDF](figures/i003-final-curves.pdf)

The registered test evaluation ran once, 10 seconds after that commit, on the five kept checkpoints, as the project's
test accesses 15 to 19: test AUC 0.89881, 0.89916, 0.89900, 0.89908 and 0.89920, a mean of 0.89905 ± 0.00016, and
0.0001 to 0.0003 above the val AUC of the same checkpoints. Paired by seed with E022's test AUCs, the difference is
+0.00734 (95% CI +0.00508 to +0.00961, t = 9.00 with 4 degrees of freedom, p = 0.0008): "above E022 on test" by the
registered rule. The comparison holds at the checkpoints the two experiments keep, the 1-epoch EMA at epochs 70 to 75
for E028 and 87 to 99 for E022; at the final weights E028 lies 0.0067 below E022 on validation (0.88108 against
0.88775; section 6). E022's seed 7, the one that collapsed, gives the largest difference, +0.0104, and the other four
seeds +0.0056 to +0.0071 (without seed 7, post hoc: +0.0066, p = 0.0003 with 3 degrees of freedom). On the shared test
rows, DeLong's paired test puts each seed's difference 36 to 57 standard errors above zero.

Against the 0.893 of "DN 6 layers" in Suppl. Table 3 [@Baldi2014Searching] the one-sample t-test gives +0.00605 (95% CI
+0.00586 to +0.00624, p = 1.1e-7), "above 0.893" by the registered wording. The p-value measures the distance from the
number 0.893, which Suppl. Table 3 gives without a spread or a run count and which is treated as exact; it leaves out
how much the paper's network varies between initializations. If 0.893 carried the spread of Table 1's DN, 0.002 over
five initializations, Welch's test would give p = 0.0024 (post hoc). Against Table 1's DN on the complete features,
0.885 ± 0.002 [@Baldi2014Searching], the difference is +0.01405 (95% CI +0.01157 to +0.01653; descriptive), and our
reproduction of that network under the authors' 2014 stopping rule, E003, gave 0.8836 ± 0.0019 on the same test rows.
Both comparisons set a larger network trained by another recipe against networks trained for longer. E028 has 1,071,105
parameters (E022: 1,065,985), 3.8 times the 279,901 of Table 1's DN and 2.9 times the 370,201 we count for "DN 6 layers"
(28-300×5-1; the paper gives no count), and trained for 120 epochs at batch 1024; E003's runs stopped at epochs 843 to
893, and the paper reports "200-1000 epochs" for its networks [@Baldi2014Searching, Methods]. Counted as parameters
times rows seen, E028 used 0.51 to 0.54 of E003's training arithmetic, in 1.5 active hours per seed against E003's 9.8
to 13.9 on the same machine, where E003's batch of 100 rows is overhead-bound (lesson
`batch-100-sgd-is-overhead-bound-on-apple-m5`; `analysis/i003_final_test_noise.py`, section 5).

These tests use the variance between seeds only. The five runs are scored on the same 500,000 test rows, and their
DeLong errors correlate at 0.96 between seeds, so the evaluation error of the five-seed mean is 0.00042, close to one
run's DeLong standard error and 5.9 times the error between seeds, 0.00007; more seeds would not reduce it. The margin
over 0.893 is 14.5 such errors, where the registration counts a margin below two of them, 0.0008, as one that another
draw of test rows could erase. For the paired comparison with E022 the evaluation error of the mean difference is
0.00011, against 0.00082 between seeds (post hoc, `analysis/i003_final_test_noise.py`). TASK.md objective 2 is not yet
claimed: it waits for E004's registered evaluation (queue q007, still training), the comparison with it by Welch's
test, and a rigor review. The rigor review of the test claims accepted them with the caveats this section states.

The registration states these conditions with the result. The final model is the 1-epoch weight EMA kept at its best val
AUC, with BatchNorm statistics re-estimated on 262,144 training rows, a weight average within one run selected on
validation, not an ensemble; E003's DN, and in the authors' released code the paper's networks (paper card
arxiv:1402.4735, Training protocol), are read at their final weights. BatchNorm was chosen on seeds 1 to 3 at 40 epochs
by the screen's rule, fixed before its runs, among three fixes, and seeds 4 to 8 chose nothing but the checkpoint, on
validation. E022 was evaluated on test before the screen was designed, so its test AUCs were known when the screen's
rules were written. Weight decay 2e-2 was tuned without normalization (I002). Every selection in the project used the
same 500,000 validation rows; only the test reading is free of selection.

E029, the same configuration at weight decay 4e-2 with the same seeds, passes its rules: no seed fails (auc_fall_max
0.0028 to 0.0080), and its kept EMA, at epochs 88 to 93, lies 0.00020 above E028's on validation (95% CI +0.00007 to
+0.00034, paired t p = 0.013). The difference is below the +0.001 to +0.006 predicted and about half the evaluation
error of a five-seed mean, so the two decays tie at the kept checkpoint. E029 has no test evaluation: E028 carries
objective 2 as registered, by an amendment written before the test look, and a later test of E029 would be
descriptive. The higher decay acts on the late phase instead: E029's final weights end 0.00751 above E028's (p =
2.7e-7), and its live val AUC falls by 0.0047 from its peak instead of 0.0105 (section 6).

## 6. Discussion and limitations
BatchNorm acts where section 1 located the collapse. Each collapse began with a few batches of very large loss whose
updates moved the pre-activations of whole hidden layers into SiLU's flat negative region; AdamW's second-moment
estimates of those layers then decayed, and nothing in an unnormalized network moved them back. The paper that
introduced the transform places it "immediately before the nonlinearity" [@Ioffe2015BatchNA, Sec. 3.2] and argues
that, by normalizing activations throughout the network, it "prevents the training from getting stuck in the saturated
regimes of nonlinearities" [@Ioffe2015BatchNA, Sec. 3.3]. The runs agree with it: no unit is dead by this issue's criterion in any BatchNorm run of the screen or of E028,
and in E028's seed 7 the update RMS reached 2.3 or more at 49 of the 3,765 steps on which E022's seed 7 collapsed,
without a rise of the loss. The normalization changes what a large update does to the next layer's inputs, not whether
such updates occur. This reading is consistent with the step-level records but was not tested by an experiment that
removes the re-centring alone.

The evidence that BatchNorm prevents the collapse comes from the screen: 0 of 6 seeds against 6 of 6 in two settings at
40 epochs (section 4). At 120 epochs and weight decay 2e-2, five seeds without a failure would occur with probability
0.24 at the failure rate of E019 and E022 if BatchNorm did nothing, so E028 shows that BatchNorm brings no failure of its
own over the long schedule, and adds only weak evidence of prevention there. BatchNorm was run at depth 5 only: the
depth-8 collapse in this issue's title was prevented by LayerNorm with identity shortcuts (E027), at a val AUC below the
5-layer network's. All runs used AdamW at lr 4e-3 (2e-3 at depth 8) and batches of 1,024 rows, over which BatchNorm
computes its statistics; no other batch size or optimizer was tested.

BatchNorm also changes the late phase of training, which the final model avoids only through its checkpoint. With E022's
schedule and decay, the live val AUC peaks at epochs 80 to 87 and falls by 0.0105 ± 0.0004 by epoch 120 (E022: 0.0004 ±
0.0004), the 1-epoch EMA by 0.0173 ± 0.0006 from its peak at epochs 70 to 75, and at the final weights the val BCE
exceeds the BCE of 500,000 training rows by 0.127, against 0.037 for E022; the final weights end 0.0067 below E022's on
validation. The measurements point to how the decay acts on weights whose scale BatchNorm removes. With BatchNorm,
"backpropagation through a layer is unaffected by the scale of its parameters" [@Ioffe2015BatchNA, Sec. 3.3], so AdamW's
decoupled decay, which multiplies the weights by 1 − η_t λ at every step [@Wang2024HowTS, Sec. "AdamW as an EMA"], no
longer shrinks the function computed by the hidden layers, as it does in E022; it sets the norm of their weights against
the updates. A norm recursion for scale-invariant weights under AdamW, which we derived for this analysis (issue I006,
Diagnosis), ‖W‖² ← (1 − ηλ)² ‖W‖² + η² D ρ², with learning rate η, decay λ, D weights in the matrix and ρ the root mean
square of the normalized update (measured at every step of E028's seed 7 and scaled to each run), reproduces the norms
of hidden layers 2 to 4 at every saved checkpoint of the live weights, up to factors of 1.04 to 1.29 that are nearly
constant within each layer, in E028 and E029 (`analysis/i003_final_diagnosis.py`, section 4). Between the kept EMA and
the final weights the hidden norms fall to 0.40 to 0.45 of their value (E022: 0.81 to 0.85 in layers 2 to 4). The angle
a layer turns per update, η √D ρ / ‖W‖, therefore decays more slowly than the learning rate: in layer 3 it is at 0.38 of
its epoch-30 value at epoch 90, where the learning rate is at 0.18 of its own, and layers 2 to 4 still turn by 28 to 32
degrees between the live peak and epoch 120 (E022: 5 to 7 degrees, from its later peak). The output layer, decayed but
not scale-invariant, grows 1.76 times in norm from the kept EMA to epoch 120, and the calibration part of the rise in
val BCE, 39% of it, comes with that growth. At weight decay 4e-2 (E029) the decline is halved and starts later. These
runs do not separate the slow decay of the angular step from the two other differences to E022, the loss of the decay's
shrinking of the hidden function and the growth of the output scale; issue I006-batchnorm-mlp-memorizes-late-in-the-cosi
follows the problem with its own metric and fixes.

![Weight norms, angular step and memorization in the final runs](figures/i003-final-mechanism.png)

(a) Frobenius norm of hidden layer 3's weights, which feed the third BatchNorm: the norm recursion with seed 7's
measured update RMS (lines; E028 solid, E029 dashed) and the measured norms of each seed's checkpoints (open squares:
kept 1-epoch EMA; dots: live peak; triangles: the first early-stopping signal; diamonds: epoch 120). (b) Layer 3's
angle per update, η √D ρ / ‖W‖, from the recursion (log scale), with seed 7's update RMS for both runs; dotted, E028's
step if ‖W‖ kept its epoch-30 value, the decay of the learning rate alone; each seed's 1-epoch EMA peak (filled) and
live peak (open) on the curves. (c) Running training BCE in training mode, mean ± 1 standard deviation over seeds 4 to
8, from epoch 50. (d) Val BCE minus the BCE of 500,000 training rows read in evaluation mode, at each seed's kept EMA,
live peak, first early-stopping signal and epoch 120; E022 seed 7's first signal, at epoch 49, lies off the axis.
Colours: E022 grey, E028 blue, E029 orange. Made by `analysis/i003_final_diagnosis.py`, sections 4 and 6.
[PDF](figures/i003-final-mechanism.pdf)

The final model's result therefore rests on selecting the EMA on validation, the largest threat to its validity. The
EMA was read after each of the 120 epochs on the same 500,000 validation rows that every earlier selection in the
project used. Two checks bound the cost: fits centred on each peak put the selection's optimism at no more than 0.00004
per seed, and the test AUCs came out 0.0001 to 0.0003 above the val AUCs of the same checkpoints. A schedule whose
final weights do not decline, so that no epoch has to be selected, would remove the threat; that is the aim of I006.

Two further limits bear on the comparisons. Under weight decay many BatchNorm gains go to nearly zero: at the kept
checkpoints 52 to 55% of hidden layer 1 and 51 to 58% of layer 5 have a gain below 1e-3 in absolute value, so the
network is narrower than its 1,071,105 parameters suggest; whether that costs accuracy was not measured. The
comparison with 0.893 is with one published value without a spread; our own five-seed measurement of that 6-layer
network under the paper's protocol (E004) is still training. Open questions: whether BatchNorm prevents the collapse at
depth 8; whether LayerNorm, which keeps no running statistics and showed no late decline within 40 epochs (section 4), matches BatchNorm over 120
epochs; and whether the 5-epoch EMA, whose best validation reading lies 0.00033 above the kept 1-epoch EMA's in E028,
should be the registered checkpoint of the next final model.

## 7. What changed in memory
At steps 1 to 3 (2026-12-15), I003-deep-modern-mlp-collapses-to-constant gained its issue metric `auc_fall_max`
(minimize), defined in its Symptom with the measurements of the four triggers, a Literature section and nine ranked
Candidate fixes. The search added 14 paper cards (arxiv:1502.03167, arxiv:1603.05027, arxiv:1607.06450,
arxiv:1706.02515, arxiv:1804.04235, arxiv:1910.07467, arxiv:2102.06171, arxiv:2302.12902, arxiv:2304.13013,
arxiv:2306.13812, arxiv:2402.18762, arxiv:2506.04805, arxiv:2609.18314 and arxiv:2612.17786) and updated four
(arxiv:2106.11189, arxiv:2106.11959, arxiv:2407.04491 and arxiv:2410.24210). The screen's records E023 to E027 were
opened before their runs with their hypotheses and decision rules; E023's rule 2 was revised before any run, after a
smoke run showed that the first version could not be met (E023, revision note). The agenda listed q012 under In
flight with the user's decision to pause q007 for it.

After the screen (2026-12-16), E023 to E027 are completed with their results, per-seed tables and analyses: E023
supported (the replays equal their originals, so the existing runs are the controls; its rule 2 is not met), E024
and E025 supported, E026 inconclusive and E027 supported. In I003-deep-modern-mlp-collapses-to-constant the status
moved from investigating to mitigated and the phase to selection; candidates 1 to 6 are marked as tested or set
aside, the Diagnosis gained the replays' single-step findings, a new paragraph records the screen's outcome and the
choice of BatchNorm, and the Resolution gives the effect sizes and what keeps the issue from being resolved before
E028. Three new technique notes record the arms: layernorm-between-the-linear-map-and-the-activation-of-each (helps),
batchnorm-between-the-linear-map-and-the-activation-of-each (helps, with the late decline, the units switched off
by a gain near 0 and the EMA readouts that need recomputed statistics) and
adam-beta2-0-95-instead-of-0-999-against-loss-spikes (testing; inconclusive). The note
residual-mlp-with-normalization-on-higgs-like-tabular-data moved from untested to testing with E027. The
troubleshooting lesson deep-unnormalized-silu-mlp-dies-under-adamw moved from hypothesis to supported, with the
tested fixes, the replays' single-step findings and the gain switch-off. The lesson
read-annealed-adamw-decline-on-a-weight-ema records that the logged EMA readouts of a BatchNorm network use the live
network's statistics and must be recomputed for the EMA weights, and
modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine that with BatchNorm the decline comes earlier and larger,
and with LayerNorm not within 40 epochs. The cards arxiv:1502.03167, arxiv:1603.05027, arxiv:1607.06450,
arxiv:1803.05407, arxiv:2304.13013, arxiv:2402.18762, arxiv:2407.04491, arxiv:2411.18704, arxiv:2506.04805 and
arxiv:2612.17786 record the screen's results under Ideas to test. The new issue
I005-batchnorm-ema-readouts-use-live-statistics records the EMA readout fault, its evidence and its fix. E028,
I003's final model, and E029, BatchNorm at weight decay 4e-2 against E028 on validation, were opened before their
runs with their decision rules, E028 with its registered test evaluation. The agenda lists the BatchNorm arm under
Current best as a screen result on validation, records q012 as finished and q013 as in preparation under In flight,
gives I003 and I005 under Open issues, records the step-4 decisions and E028's registration in its Decision log, and
puts I003's step 5 first under Next up.

At step 6 (2026-12-17), E028 and E029 were completed as supported, each with the registered readout copied verbatim
into its Results and with the amendments written after the validation readout and before the test look: E028 carries
objective 2, a later test of E029 would be descriptive, and E028's p-values are read beside the evaluation noise of a
five-seed mean. E028's Results also hold its test part. I003-deep-modern-mlp-collapses-to-constant moved to resolved,
with a Resolution paragraph that gives the validation verdict, committed before the test look, and the test result.
I005-batchnorm-ema-readouts-use-live-statistics gained the post hoc check of the kept EMA checkpoints in its Symptom.
The new issue I006-batchnorm-mlp-memorizes-late-in-the-cosi records the late memorization of the BatchNorm network,
its measured mechanism and its metric auc_ema1_drop, and I002-modern-mlp-peaks-early-then-memorizes notes that its
mitigation does not carry over to BatchNorm networks. The lessons deep-unnormalized-silu-mlp-dies-under-adamw,
modern-adamw-mlp-on-full-higgs-memorizes-late-in-the-cosine and read-annealed-adamw-decline-on-a-weight-ema, the
technique note batchnorm-between-the-linear-map-and-the-activation-of-each and the cards arxiv:1502.03167,
arxiv:1803.05407 and arxiv:2411.18704 record the final results. The agenda lists E028 under Current best, records the
decisions of step 6 in its Decision log and puts I005 and I006 next.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i003-replay-wd4e-2/c7116377e7-s3` | 3 | completed | 40 | 33m10s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-replay-dropout01/8ee4930a6d-s2` | 2 | completed | 40 | 30m36s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-control-8x512/313046bbf4-s3` | 3 | completed | 40 | 58m29s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-replay-final/e436bf34ef-s7` | 7 | completed | 120 | 1h35m | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-ln/e195d658fc-s1` | 1 | completed | 40 | 33m29s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-ln/e195d658fc-s2` | 2 | completed | 40 | 33m58s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-ln/e195d658fc-s3` | 3 | completed | 40 | 42m23s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-ln/e70557712c-s1` | 1 | completed | 40 | 32m37s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-ln/e70557712c-s2` | 2 | completed | 40 | 31m06s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-ln/e70557712c-s3` | 3 | completed | 40 | 30m46s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-ln/489c1e4dce-s1` | 1 | completed | 40 | 30m48s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-ln/489c1e4dce-s2` | 2 | completed | 40 | 30m36s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-ln/489c1e4dce-s3` | 3 | completed | 40 | 30m16s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-bn/a19bd4bd39-s1` | 1 | completed | 40 | 32m26s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-bn/a19bd4bd39-s2` | 2 | completed | 40 | 33m32s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-bn/a19bd4bd39-s3` | 3 | completed | 40 | 43m32s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-bn/66abf80829-s1` | 1 | completed | 40 | 30m23s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-bn/66abf80829-s2` | 2 | completed | 40 | 29m44s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-bn/66abf80829-s3` | 3 | completed | 40 | 29m45s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-bn/92e932d6a4-s1` | 1 | completed | 40 | 29m16s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-bn/92e932d6a4-s2` | 2 | completed | 40 | 29m13s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-bn/92e932d6a4-s3` | 3 | completed | 40 | 29m02s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-b2/4bebfc40a5-s1` | 1 | completed | 40 | 24m33s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-b2/4bebfc40a5-s2` | 2 | completed | 40 | 25m03s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-dropout01-b2/4bebfc40a5-s3` | 3 | completed | 40 | 26m34s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-b2/d496aa2a64-s1` | 1 | completed | 40 | 24m48s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-b2/d496aa2a64-s2` | 2 | completed | 40 | 24m16s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd4e-2-b2/d496aa2a64-s3` | 3 | completed | 40 | 24m14s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-b2/5cbf7157a0-s1` | 1 | completed | 40 | 24m05s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-b2/5cbf7157a0-s2` | 2 | completed | 40 | 23m51s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-wd2e-2-b2/5cbf7157a0-s3` | 3 | completed | 40 | 23m46s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-8x512-ln-res/a21b1de519-s1` | 1 | completed | 40 | 58m14s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-8x512-ln-res/a21b1de519-s2` | 2 | completed | 40 | 53m59s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-8x512-ln-res/a21b1de519-s3` | 3 | completed | 40 | 53m51s | `f3c11d9de8` with uncommitted changes | mps |
| `i003-final/1732524321-s4` | 4 | completed | 120 | 1h31m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s5` | 5 | completed | 120 | 1h30m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s6` | 6 | completed | 120 | 1h30m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s7` | 7 | completed | 120 | 1h58m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final/1732524321-s8` | 8 | completed | 120 | 1h29m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s4` | 4 | completed | 120 | 1h28m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s5` | 5 | completed | 120 | 1h28m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s6` | 6 | completed | 120 | 1h37m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s7` | 7 | completed | 120 | 1h40m | `0e0b100c9f` with uncommitted changes | mps |
| `i003-final-wd4e-2/ece0601371-s8` | 8 | completed | 120 | 1h36m | `0e0b100c9f` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s4` | 4 | completed | 120 | 1h19m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s5` | 5 | completed | 120 | 1h16m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s6` | 6 | completed | 120 | 1h17m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s7` | 7 | completed | 120 | 1h18m | `a01ba07e71` with uncommitted changes | mps |
| `i002-final/e436bf34ef-s8` | 8 | completed | 120 | 1h18m | `a01ba07e71` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `c7116377e7` | `configs/modern/i003_replay_wd4e-2.yaml` | none |
| `8ee4930a6d` | `configs/modern/i003_replay_dropout01.yaml` | none |
| `313046bbf4` | `configs/modern/i003_control_8x512.yaml` | none |
| `e436bf34ef` | `configs/modern/i003_replay_final.yaml` | none |
| `e195d658fc` | `configs/modern/i003_dropout01_ln.yaml` | none |
| `e70557712c` | `configs/modern/i003_wd4e-2_ln.yaml` | none |
| `489c1e4dce` | `configs/modern/i003_wd2e-2_ln.yaml` | none |
| `a19bd4bd39` | `configs/modern/i003_dropout01_bn.yaml` | none |
| `66abf80829` | `configs/modern/i003_wd4e-2_bn.yaml` | none |
| `92e932d6a4` | `configs/modern/i003_wd2e-2_bn.yaml` | none |
| `4bebfc40a5` | `configs/modern/i003_dropout01_b2.yaml` | none |
| `d496aa2a64` | `configs/modern/i003_wd4e-2_b2.yaml` | none |
| `5cbf7157a0` | `configs/modern/i003_wd2e-2_b2.yaml` | none |
| `a21b1de519` | `configs/modern/i003_8x512_ln_res.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | none |
| `1732524321` | `configs/modern/i003_final.yaml` | `+runtime.diagnostics=true` `+runtime.diag_window_steps=25` `+runtime.diag_probe_every_steps=250` |
| `ece0601371` | `configs/modern/i003_final_wd4e-2.yaml` | none |
| `e436bf34ef` | `configs/modern/i002_final.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q012-i003-screen.yaml
labmind queue run queue/q013-i003-final.yaml
labmind queue run queue/q011-i002-final.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (49 runs). Hardware: Apple M5, Apple GPU (MPS) (49 runs). 49 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 10 of the project's 19 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s4` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8917, discovery_z 6.8394 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s5` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8927, discovery_z 6.8629 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s6` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8934, discovery_z 6.8791 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s7` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8886, discovery_z 6.6631 |
| 2026-12-15 21:43 | `i002-final/e436bf34ef-s8` | test | E022 (I002 final model): pre-registered 5-seed test evaluat… | auc 0.8921, discovery_z 6.8536 |
| 2026-12-17 20:02 | `i003-final/1732524321-s4` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8988, discovery_z 7.1667 |
| 2026-12-17 20:02 | `i003-final/1732524321-s5` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1713 |
| 2026-12-17 20:02 | `i003-final/1732524321-s6` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8990, discovery_z 7.1714 |
| 2026-12-17 20:02 | `i003-final/1732524321-s7` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8991, discovery_z 7.1900 |
| 2026-12-17 20:02 | `i003-final/1732524321-s8` | test | E028 (I003 final model): pre-registered 5-seed test evaluat… | auc 0.8992, discovery_z 7.1350 |
<!-- labmind:end provenance -->

The discovery_z column of the test-set table is the project's Asimov significance, which is not comparable with the
paper's σ values: the paper does not give its formula (paper card arxiv:1402.4735, Ambiguities 4).

## References
<!-- labmind:begin references -->
The text cites 23 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015 (Semantic Scholar). [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro, et al. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*. ICML 2023 (arXiv comment). [arXiv:2302.12902](https://arxiv.org/abs/2302.12902). BibTeX key `Sokar2023TheDN`; paper card [arxiv:2302.12902](../../memory/literature/papers/arxiv-2302.12902.md).
- Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, et al. (2023). *Stable and low-precision training for large-scale vision-language models*. NeurIPS 2023 (arXiv comment). [arXiv:2304.13013](https://arxiv.org/abs/2304.13013). BibTeX key `Wortsman2023StableAL`; paper card [arxiv:2304.13013](../../memory/literature/papers/arxiv-2304.13013.md).
- Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, et al. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021 (arXiv comment). [arXiv:2106.11959](https://arxiv.org/abs/2106.11959). BibTeX key `Gorishniy2021Revisiting`; paper card [arxiv:2106.11959](../../memory/literature/papers/arxiv-2106.11959.md).
- Yury Gorishniy, Akim Kotelnikov, and Artem Babenko (2024). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025 (arXiv comment). [arXiv:2410.24210](https://arxiv.org/abs/2410.24210). BibTeX key `Gorishniy2024TabMAT`; paper card [arxiv:2410.24210](../../memory/literature/papers/arxiv-2410.24210.md).
- David Holzmüller, Léo Grinsztajn, and Ingo Steinwart (2024). *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data*. NeurIPS 2024 (arXiv comment). [arXiv:2407.04491](https://arxiv.org/abs/2407.04491). BibTeX key `Holzmller2024Better`; paper card [arxiv:2407.04491](../../memory/literature/papers/arxiv-2407.04491.md).
- Günter Klambauer, Thomas Unterthiner, Andreas Mayr, et al. (2017). *Self-Normalizing Neural Networks*. Advances in Neural Information Processing Systems 30 (NIPS 2017). [arXiv:1706.02515](https://arxiv.org/abs/1706.02515). BibTeX key `Klambauer2017SelfNormalizingNN`; paper card [arxiv:1706.02515](../../memory/literature/papers/arxiv-1706.02515.md).
- Yating Fang, Hao Wang, and Ahmed Aziz Ezzat (2026). *Do Dead Units Stay Dead? A Unit-Level Study of Loss of Plasticity*. [arXiv:2612.17786](https://arxiv.org/abs/2612.17786). BibTeX key `Fang2026Do`; paper card [arxiv:2612.17786](../../memory/literature/papers/arxiv-2612.17786.md).
- Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton (2016). *Layer Normalization*. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450). BibTeX key `Ba2016LayerN`; paper card [arxiv:1607.06450](../../memory/literature/papers/arxiv-1607.06450.md).
- Clare Lyle, Zeyu Zheng, Khimya Khetarpal, et al. (2024). *Disentangling the Causes of Plasticity Loss in Neural Networks*. CoLLAs 2024 (PMLR 274). [arXiv:2402.18762](https://arxiv.org/abs/2402.18762). BibTeX key `Lyle2024DisentanglingTC`; paper card [arxiv:2402.18762](../../memory/literature/papers/arxiv-2402.18762.md).
- Arlind Kadra, Marius Lindauer, Frank Hutter, et al. (2021). *Well-tuned Simple Nets Excel on Tabular Datasets*. NeurIPS 2021. [arXiv:2106.11189](https://arxiv.org/abs/2106.11189). BibTeX key `Kadra2021Welltuned`; paper card [arxiv:2106.11189](../../memory/literature/papers/arxiv-2106.11189.md).
- Shibhansh Dohare, J. Fernando Hernandez-Garcia, Parash Rahman, et al. (2023). *Maintaining Plasticity in Deep Continual Learning*. [arXiv:2306.13812](https://arxiv.org/abs/2306.13812). BibTeX key `Dohare2023MaintainingPI`; paper card [arxiv:2306.13812](../../memory/literature/papers/arxiv-2306.13812.md).
- Zhiwei Bai, Zhangchen Zhou, Jiajie Zhao, et al. (2025). *Adaptive Preconditioners Trigger Loss Spikes in Adam*. ICML 2026 (arXiv comment). [arXiv:2506.04805](https://arxiv.org/abs/2506.04805). BibTeX key `Bai2025AdaptivePT`; paper card [arxiv:2506.04805](../../memory/literature/papers/arxiv-2506.04805.md).
- Noam Shazeer and Mitchell Stern (2018). *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost*. ICML 2018 (Semantic Scholar). [arXiv:1804.04235](https://arxiv.org/abs/1804.04235). BibTeX key `Shazeer2018AdafactorAL`; paper card [arxiv:1804.04235](../../memory/literature/papers/arxiv-1804.04235.md).
- Gaoxiang Tang, Huanran Chen, and Ziming Liu (2026). *Beyond Quadratic Loss: The Stability Phase Diagram of Adam*. [arXiv:2609.18314](https://arxiv.org/abs/2609.18314). BibTeX key `Tang2026BeyondQL`; paper card [arxiv:2609.18314](../../memory/literature/papers/arxiv-2609.18314.md).
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, et al. (2016). *Identity Mappings in Deep Residual Networks*. ECCV 2016 (arXiv comment). [arXiv:1603.05027](https://arxiv.org/abs/1603.05027). BibTeX key `He2016IdentityMI`; paper card [arxiv:1603.05027](../../memory/literature/papers/arxiv-1603.05027.md).
- Andrew Brock, Soham De, Samuel L. Smith, et al. (2021). *High-Performance Large-Scale Image Recognition Without Normalization*. ICML 2021 (Semantic Scholar). [arXiv:2102.06171](https://arxiv.org/abs/2102.06171). BibTeX key `Brock2021HighPerformanceLI`; paper card [arxiv:2102.06171](../../memory/literature/papers/arxiv-2102.06171.md).
- Xi Wang and Laurence Aitchison (2024). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- Biao Zhang and Rico Sennrich (2019). *Root Mean Square Layer Normalization*. NeurIPS 2019 (arXiv comment). [arXiv:1910.07467](https://arxiv.org/abs/1910.07467). BibTeX key `Zhang2019RootMS`; paper card [arxiv:1910.07467](../../memory/literature/papers/arxiv-1910.07467.md).
- Konwoo Kim, Suhas Kotha, Percy Liang, et al. (2025). *Pre-training under infinite compute*. ICLR 2026. [arXiv:2509.14786](https://arxiv.org/abs/2509.14786). BibTeX key `Kim2025PretrainingUI`; paper card [arxiv:2509.14786](../../memory/literature/papers/arxiv-2509.14786.md).
- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. [arXiv:1803.05407](https://arxiv.org/abs/1803.05407). BibTeX key `Izmailov2018Averaging`; paper card [arxiv:1803.05407](../../memory/literature/papers/arxiv-1803.05407.md).
- Daniel Morales-Brotons, Thijs Vogels, and Hadrien Hendrikx (2024). *Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits*. Transactions on Machine Learning Research 2024. [arXiv:2411.18704](https://arxiv.org/abs/2411.18704). BibTeX key `MoralesBrotons2024Exponential`; paper card [arxiv:2411.18704](../../memory/literature/papers/arxiv-2411.18704.md).
<!-- labmind:end references -->
