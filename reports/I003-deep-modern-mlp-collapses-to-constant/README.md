# Unnormalized SiLU MLPs trained by AdamW collapse to a constant output

<!-- labmind:begin facts -->
This report documents issue [I003-deep-modern-mlp-collapses-to-constant](../../memory/issues/I003-deep-modern-mlp-collapses-to-constant.md), which has status investigating and severity medium. The study is at step 3 of 6 of the fix workflow (fix experiments). Steps 1 and 2 are done (problem and evidence; fixes from the literature), and steps 4 to 6 remain (best fix and memory update; final model; final report).

The problem is measured by `val_auc_fall_max` (lower is better), read at the checkpoint that `val_auc` selects. The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The study's experiments are [E023](../../memory/experiments/E023-i003-screen-controls-three-collapses-rep.md) (screening, queued), [E024](../../memory/experiments/E024-layernorm-before-the-activation-against.md) (screening, queued), [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md) (screening, queued), [E026](../../memory/experiments/E026-adam-beta2-0-95-instead-of-0-999-against.md) (screening, queued), and [E027](../../memory/experiments/E027-layernorm-with-residual-connections-at-d.md) (screening, queued).

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup I003-deep-modern-mlp-collapses-to-constant` (labmind 0.2.0, 2026-12-15); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
<!-- Written last, three to six sentences, for a reader who opens nothing else: the problem and its size, its
cause, the fix and the paper it came from, its effect with uncertainty on the issue metric and on the primary
metric, and the final model's result. This paragraph becomes the abstract. Delete this comment when done. -->

## 1. Problem and evidence
<!-- labmind:begin evidence -->
The problem shows in these runs, listed in the issue's `evidence` field:

| Run | State | Seed | Best val_auc | At epoch | val_auc_fall_max at that checkpoint |
| :-- | :-- | :-- | --: | --: | --: |
| `modern-mlp-adamw-8x512/313046bbf4-s1` | completed | 1 | 0.8547 | 3 | not logged |
| `modern-mlp-adamw-8x512/313046bbf4-s2` | completed | 2 | 0.8621 | 6 | not logged |
| `i002-final/e436bf34ef-s7` | completed | 7 | 0.8874 | 119 | not logged |

The issue also cites [E008](../../memory/experiments/E008-depth-8-hidden-layers-of-512-against-5-m.md), [E015](../../memory/experiments/E015-dropout-0-1-on-every-hidden-layer-of-the.md), [E016](../../memory/experiments/E016-dropout-0-2-on-every-hidden-layer-of-the.md), `script:analysis/i002_screen_diagnosis.py`, [E020](../../memory/experiments/E020-weight-decay-4e-2-against-2e-2-for-the-l.md), `script:analysis/i002_confirm_diagnosis.py`, [E022](../../memory/experiments/E022-final-model-of-i002-weight-decay-2e-2-at.md), `script:analysis/i002_final_diagnosis.py`, and `script:analysis/i003_evidence.py` as evidence.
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
| [E023](../../memory/experiments/E023-i003-screen-controls-three-collapses-rep.md) | I003 screen controls: three collapses replayed with step-le… | screening | queued | pending | 0 runs | `queue/q012-i003-screen.yaml` | Training is deterministic on this machine: replays of three collapses (E015 s2, E020 s3, E022 s7) under the current code, with step-level diagnostics on, reproduce every training record and validation evaluation of the… |
| [E024](../../memory/experiments/E024-layernorm-before-the-activation-against.md) | LayerNorm before the activation against the collapse to a c… | screening | queued | pending | 0 runs | `queue/q012-i003-screen.yaml` | LayerNorm between each hidden layer's linear map and its SiLU (model.norm: layer) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs with dropout 0.1 (bed A; control E015, 3 of 3 c… |
| [E025](../../memory/experiments/E025-batchnorm-before-the-activation-against.md) | BatchNorm before the activation against the collapse to a c… | screening | queued | pending | 0 runs | `queue/q012-i003-screen.yaml` | BatchNorm between each hidden layer's linear map and its SiLU (model.norm: batch) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs with dropout 0.1 (bed A; control E015, 3 of 3 c… |
| [E026](../../memory/experiments/E026-adam-beta2-0-95-instead-of-0-999-against.md) | Adam beta2 0.95 instead of 0.999 against the collapse to a… | screening | queued | pending | 0 runs | `queue/q012-i003-screen.yaml` | AdamW with beta2 0.95 instead of 0.999 (optim.betas: [0.9, 0.95]) prevents the collapse: none of 3 seeds collapses or loses 0.05 val AUC between two epochs with dropout 0.1 (bed A; control E015, 3 of 3 collapsed) or wit… |
| [E027](../../memory/experiments/E027-layernorm-with-residual-connections-at-d.md) | LayerNorm with residual connections at depth 8 against the… | screening | queued | pending | 0 runs | `queue/q012-i003-screen.yaml` | At depth 8 (8x512, lr 2e-3, weight decay 1e-4; bed B), LayerNorm before each SiLU with identity shortcuts around hidden layers 2-8 (model.norm: layer, model.residual: true) prevents the collapse: none of 3 seeds collaps… |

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
### Screening

No runs yet: E023 (queued), E024 (queued), E025 (queued), E026 (queued), and E027 (queued).
<!-- labmind:end results -->

<!-- What the numbers show, rule by rule, and the rigor review's verdict with its caveats. Delete this comment
when done. -->

## 5. Best fix and final model
<!-- The fix chosen and why; how it was combined with the best configuration so far; the final runs (seeds,
fidelity); the pre-registered test evaluation and its result; where the final model's checkpoints are. Delete
this comment when done. -->

## 6. Discussion and limitations
<!-- Why the fix works (the mechanism), when it should not be expected to, the largest threat to validity and what
would remove it, open questions. Delete this comment when done. -->

## 7. What changed in memory
<!-- The issue's status, the experiments' verdicts, the lessons and techniques created or updated, and the agenda
decisions, by id. Delete this comment when done. -->

## Reproducibility
<!-- labmind:begin provenance -->
No runs yet.
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 19 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro, et al. (2023). *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*. [arXiv:2302.12902](https://arxiv.org/abs/2302.12902). BibTeX key `Sokar2023TheDN`; paper card [arxiv:2302.12902](../../memory/literature/papers/arxiv-2302.12902.md).
- Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, et al. (2023). *Stable and low-precision training for large-scale vision-language models*. [arXiv:2304.13013](https://arxiv.org/abs/2304.13013). BibTeX key `Wortsman2023StableAL`; paper card [arxiv:2304.13013](../../memory/literature/papers/arxiv-2304.13013.md).
- Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, et al. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021 (arXiv comment). [arXiv:2106.11959](https://arxiv.org/abs/2106.11959). BibTeX key `Gorishniy2021Revisiting`; paper card [arxiv:2106.11959](../../memory/literature/papers/arxiv-2106.11959.md).
- Yury Gorishniy, Akim Kotelnikov, and Artem Babenko (2024). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025 (arXiv comment). [arXiv:2410.24210](https://arxiv.org/abs/2410.24210). BibTeX key `Gorishniy2024TabMAT`; paper card [arxiv:2410.24210](../../memory/literature/papers/arxiv-2410.24210.md).
- David Holzmüller, Léo Grinsztajn, and Ingo Steinwart (2024). *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data*. NeurIPS 2024 (arXiv comment). [arXiv:2407.04491](https://arxiv.org/abs/2407.04491). BibTeX key `Holzmller2024Better`; paper card [arxiv:2407.04491](../../memory/literature/papers/arxiv-2407.04491.md).
- Günter Klambauer, Thomas Unterthiner, Andreas Mayr, et al. (2017). *Self-Normalizing Neural Networks*. Advances in Neural Information Processing Systems 30 (NIPS 2017). [arXiv:1706.02515](https://arxiv.org/abs/1706.02515). BibTeX key `Klambauer2017SelfNormalizingNN`; paper card [arxiv:1706.02515](../../memory/literature/papers/arxiv-1706.02515.md).
- Yating Fang, Hao Wang, and Ahmed Aziz Ezzat (2026). *Do Dead Units Stay Dead? A Unit-Level Study of Loss of Plasticity*. [arXiv:2612.17786](https://arxiv.org/abs/2612.17786). BibTeX key `Fang2026Do`; paper card [arxiv:2612.17786](../../memory/literature/papers/arxiv-2612.17786.md).
- Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton (2016). *Layer Normalization*. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450). BibTeX key `Ba2016LayerN`; paper card [arxiv:1607.06450](../../memory/literature/papers/arxiv-1607.06450.md).
- Sergey Ioffe and Christian Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167). BibTeX key `Ioffe2015BatchNA`; paper card [arxiv:1502.03167](../../memory/literature/papers/arxiv-1502.03167.md).
- Clare Lyle, Zeyu Zheng, Khimya Khetarpal, et al. (2024). *Disentangling the Causes of Plasticity Loss in Neural Networks*. [arXiv:2402.18762](https://arxiv.org/abs/2402.18762). BibTeX key `Lyle2024DisentanglingTC`; paper card [arxiv:2402.18762](../../memory/literature/papers/arxiv-2402.18762.md).
- Arlind Kadra, Marius Lindauer, Frank Hutter, et al. (2021). *Well-tuned Simple Nets Excel on Tabular Datasets*. NeurIPS 2021. [arXiv:2106.11189](https://arxiv.org/abs/2106.11189). BibTeX key `Kadra2021Welltuned`; paper card [arxiv:2106.11189](../../memory/literature/papers/arxiv-2106.11189.md).
- Shibhansh Dohare, J. Fernando Hernandez-Garcia, Parash Rahman, et al. (2023). *Maintaining Plasticity in Deep Continual Learning*. [arXiv:2306.13812](https://arxiv.org/abs/2306.13812). BibTeX key `Dohare2023MaintainingPI`; paper card [arxiv:2306.13812](../../memory/literature/papers/arxiv-2306.13812.md).
- Zhiwei Bai, Zhangchen Zhou, Jiajie Zhao, et al. (2025). *Adaptive Preconditioners Trigger Loss Spikes in Adam*. [arXiv:2506.04805](https://arxiv.org/abs/2506.04805). BibTeX key `Bai2025AdaptivePT`; paper card [arxiv:2506.04805](../../memory/literature/papers/arxiv-2506.04805.md).
- Noam Shazeer and Mitchell Stern (2018). *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost*. [arXiv:1804.04235](https://arxiv.org/abs/1804.04235). BibTeX key `Shazeer2018AdafactorAL`; paper card [arxiv:1804.04235](../../memory/literature/papers/arxiv-1804.04235.md).
- Gaoxiang Tang, Huanran Chen, and Ziming Liu (2026). *Beyond Quadratic Loss: The Stability Phase Diagram of Adam*. [arXiv:2609.18314](https://arxiv.org/abs/2609.18314). BibTeX key `Tang2026BeyondQL`; paper card [arxiv:2609.18314](../../memory/literature/papers/arxiv-2609.18314.md).
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, et al. (2016). *Identity Mappings in Deep Residual Networks*. [arXiv:1603.05027](https://arxiv.org/abs/1603.05027). BibTeX key `He2016IdentityMI`; paper card [arxiv:1603.05027](../../memory/literature/papers/arxiv-1603.05027.md).
- Andrew Brock, Soham De, Samuel L. Smith, et al. (2021). *High-Performance Large-Scale Image Recognition Without Normalization*. [arXiv:2102.06171](https://arxiv.org/abs/2102.06171). BibTeX key `Brock2021HighPerformanceLI`; paper card [arxiv:2102.06171](../../memory/literature/papers/arxiv-2102.06171.md).
- Xi Wang and Laurence Aitchison (2024). *How to set AdamW's weight decay as you scale model and dataset size*. ICML 2025. [arXiv:2405.13698](https://arxiv.org/abs/2405.13698). BibTeX key `Wang2024HowTS`; paper card [arxiv:2405.13698](../../memory/literature/papers/arxiv-2405.13698.md).
- Biao Zhang and Rico Sennrich (2019). *Root Mean Square Layer Normalization*. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467). BibTeX key `Zhang2019RootMS`; paper card [arxiv:1910.07467](../../memory/literature/papers/arxiv-1910.07467.md).
<!-- labmind:end references -->
