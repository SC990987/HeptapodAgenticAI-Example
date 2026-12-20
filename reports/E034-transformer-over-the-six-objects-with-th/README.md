# Transformer over the six objects with the high-level features as an event token

<!-- labmind:begin facts -->
This report documents experiment [E034-transformer-over-the-six-objects-with-th](../../memory/experiments/E034-transformer-over-the-six-objects-with-th.md) (status completed, result supported, stage screening). Its hypothesis, recorded before the runs: A transformer over six object tokens (lepton, missing energy, four jet slots, each with its own slot embedding), an event token for the seven high-level features and a class token, computing no pair quantity, reaches a peak val AUC at 40 epochs at least 0.0005 above the 5x512 MLP trained the same way; predicted 0 to +0.0010, since its published gains were over weaker MLPs on 48k-475k events.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. None of the runs in this report has been evaluated on the test set.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E034-transformer-over-the-six-objects-with-th` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
A transformer over the six reconstructed objects of a HIGGS event (the lepton, the missing energy and four jets), with
the seven high-level masses as one more token and no pair quantity computed, was screened against a 5x512 BatchNorm MLP
(E035) trained with the same 40-epoch recipe on the 10M training rows. Over three seeds its kept 1-epoch weight EMA
reached a validation AUC of 0.906720 ± 0.000310 against the MLP's 0.896677 ± 0.000119, a gain of +0.010042 (Welch t
52.4, p 5.7e-05) where 0 to +0.0010 had been predicted, and it read +0.005560 (95% CI +0.004790 to +0.006329) above
E031, the mean of five 120-epoch MLPs. It took 3.58 times the MLP's time per epoch and fitted its training rows slowly:
at fixed weights the gap of validation over training BCE grew by +0.0029 after the kept epoch, against +0.0613 for the
MLP. The registered rule gives outcome 1 (supported), and under its amendment the 40-epoch model lies above the compute
bar (0.899125 at 1.233 E028 training runs), so it may enter the final-model selection E045 without a 120-epoch run.
Every number here is on the 500,000 validation rows, which also chose the learning rate and each run's kept epoch; no
run in this report has been evaluated on the test set. E045's variant clause chose E041, this model with pair biases,
which read +0.002264 higher ([E041's report](../E041-object-transformer-with-part-pair-featur/README.md)).

## 1. Question and hypothesis
Object models from collider physics read an event as a set of reconstructed objects. Their published gains over fully
connected networks were measured on small samples, and in each of the first three studies below the fully connected
baseline either lost to another flat model of the same study (a boosted-tree model, or an MLP on engineered features) or
saw only the leading objects. On ttH multilepton events (593,390 events, 80% of them for training) a message-passing
network reached a ROC AUC of 0.7794 against 0.7632 for an MLP and 0.7710 for XGBoost, averaged over five seeds (Table
`tab:scaling`(a)); in that study XGBoost outperforms the MLP at every training fraction, and the weight decay of every
neural model was searched only up to 1e-3 [@Vicenik:2026biy]. On four-top events, with 48k training events and three
runs per model, ParticleNet and ParT without pair features scored 0 to +0.015 AUC above a fully connected network that
saw only the 12 leading objects as four-momenta (Table `tab:1dcnn` caption), against each of four backgrounds (Table
`table:1`), so that comparison changes the inputs as well as the architecture [@Builtjes2022Attention]. On ttH(ττ)
against tt̄ (80,000 events per class, 70% for training, of which 30% held out for validation), a Deep Set over the
objects reached 0.9253, against 0.9015 for an MLP on the same objects sorted by pT, flattened and padded, and 0.9198 for
an MLP on the analysis's engineered features, one model per row (Table `tab:perf`) [@Onyisi:2022hdh]. On 100M jets, ParT
without its pair features reached a 10-class macro-averaged AUC of 0.9859 against 0.9849 for ParticleNet and an accuracy
0.005 higher, with 1.08 to 1.68 times ParticleNet's background rejection across the nine signal classes (Table
`tab:jet-class`) [@Qu2022ParticleTF].

HIGGS differs from these settings. There are only six objects, and at 10M training rows the MLP already sees all 28
values. The four jet slots are not exchangeable: the share of jets with no b-tag rises from 0.490 in slot 1 to 0.649 in
slot 4, and the slots are not in pT order (`analysis/research_object_slots.py`, training rows 0-1M). A model that costs
more to train must also clear the compute bar set after E031: at c times the training time of one E028 network it has
to beat the ensemble of c E028 networks on validation (0.89878 at c = 1; 0.90026, 0.90076, 0.90101 and 0.90116 at c =
2-5; linear in between).

The hypothesis, written on 2026-12-17 before any code: a transformer over six object tokens, each with its own slot
embedding, plus an event token for the seven high-level features and a class token, computing no pair quantity,
reaches a peak validation AUC of its 1-epoch weight EMA at 40 epochs at least 0.0005 above the 5x512 MLP trained the
same way (E035). The prediction was 0 to +0.0010. With the gain defined as the three-seed mean of the kept EMA-1 val
AUC minus E035's, the rule reads: (1) gain ≥ 0.0005 and more than twice the pooled seed standard deviation: supported,
and a 120-epoch run at three seeds follows, adopted only if it beats the c-seed E028 ensemble; (2) gain below 0.0002,
or negative: refuted; (3) otherwise inconclusive. An amendment of 2026-12-19, registered after the screen started and
before any of its results was read, left the rule unchanged and added four items beside it: a read-only comparison
with E031 (0.90116, the mean probability of E028's five networks at their kept EMA-1); the compute bar at the screen's
measured c, the mean training time per seed over E028's 5,421 s; an adoption clause, under which a 40-epoch model that
satisfies rule 1 and lies above the bar may enter the final-model selection E045 as it is, the 120-epoch run becoming
optional; and the mean of seeds 2-3 beside the three-seed mean, because seed 1 starts from the same weights and data
order as the rate check that chose the learning rate.

## 2. Method
HIGGS holds 11 million simulated events, each described by 21 low-level features (the momenta of the lepton and the
four jets, the missing transverse momentum and a b-tag per jet) and seven high-level invariant masses computed from
them [@Baldi2014Searching]. The project's paper protocol trains on rows [0, 10M) and validates on the 500,000 rows [10M,
10.5M), the size of the paper's validation set [@Baldi2014Searching]; every run's log reads "train 10,000,000 x 28, val
500,000". The test rows [10.5M, 11M) are not read in this report.

The model (`model.kind: objformer`, `src/higgs/objformer.py`) builds eight tokens of width 64: a class token; an event
token, the seven high-level columns through one linear layer; the lepton (pT, η, φ) and the missing energy (magnitude,
φ), each through a linear layer of its own; and the four jets (pT, η, φ, b-tag) through one shared linear layer. Each of
the six objects adds a learned slot embedding; the slot embeddings and the class token start from a truncated normal
with SD 0.02. Four pre-norm blocks follow (a LayerNorm before the attention and before the feed-forward network), each
with four heads and a GELU feed-forward network of width 4 x 64, without dropout, and a final LayerNorm on the class
token feeds a linear head. The network has 201,857 parameters and costs 1.6075M multiply-adds per event, against 1.06M
for the MLP. The layout follows the event-level extension of SPA-NET: a separate embedding for each type of input, the
missing energy as an object that is always present, and a learnable vector among the transformer's inputs from which
the event-level output is read [@Fenton:2023ikr]. SPA-NET omits positional encodings so as not to impose an order on its
inputs [@Fenton:2023ikr], and ParT omits them because the particles of a jet are permutation invariant
[@Qu2022ParticleTF]. The HIGGS slots do carry information (section 1), hence the slot embeddings. No pair quantity,
angle difference or mass is computed: the network reads the 28 columns and nothing else.

Training uses AdamW with weight decay 2e-2 on every linear weight (embeddings and head included), batch 1,024, and a
cosine schedule over the run's epochs with one warm-up epoch and a floor of 1e-5. Weight EMAs over one and five epochs
are read on the validation rows after every epoch, and each is kept at its best val AUC (`checkpoints/ema1_best.pt` for
the 1-epoch EMA); without BatchNorm the EMAs are read as they are. The control E035 (`configs/modern/i006_control.yaml`,
queue q014) is a 5x512 SiLU MLP with BatchNorm before each SiLU, trained with AdamW at lr 4e-3 and the same weight
decay, batch, schedule and EMA readout, the EMAs' BatchNorm statistics re-estimated on 262,144 training rows.

The study ran in two stages. Stage 1 (queue q016) chose the learning rate: one 10-epoch run at seed 1 for each of 1e-3,
2e-3 and 4e-3, with the cosine fitted to the 10 epochs; the highest kept EMA-1 val AUC selects the rate, a difference
below 0.0003 going to the lower rate, and the screen runs only if an epoch takes under 270 s. Stage 2 (queue q018)
trained seeds 1-3 for 40 epochs at the selected rate (`configs/modern/e034_objformer.yaml`) on 2026-12-19, one run at a
time on the Apple M5's GPU (MPS), from commit 3f3e5ff with no change under `src/`. The rule reads the kept EMA-1 from
each run's `summary.json`; CPU readouts of the `ema1_best` checkpoints (`python -m higgs.evaluate <run> --split val
--checkpoint ema1_best --device cpu`) agree with it within 1.8e-9. `analysis/q018_rules.py` applies the rule (output:
[q018_rules.txt](../E041-object-transformer-with-part-pair-featur/tables/q018_rules.txt) in E041's report folder, with
the outputs of the other q018 scripts).

A screen epoch took 164.8 s (median over the three seeds), 3.58 times E035's 46.0 s for 1.52 times the multiply-adds
per event, and a seed 1.85-1.86 h. The mean session time, 6,685.7 s, is c = 1.233 E028 training runs; the three rate
checks took another 4,988.8 s (0.92 E028 runs), which c does not count.

## 3. Experiments
In the result tables of section 4, E034a, E034b and E034c are stage 1's 10-epoch checks at lr 1e-3, 2e-3 and 4e-3 (seed
1 each, queue q016), E034d is the 40-epoch screen at lr 2e-3 (seeds 1-3, queue q018), and E035 is the control (seeds
1-3, queue q014).

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E034](../../memory/experiments/E034-transformer-over-the-six-objects-with-th.md) | Transformer over the six objects with the high-level featur… | screening | completed | supported | 6 runs | `queue/q018-objformer-screens.yaml` | A transformer over six object tokens (lepton, missing energy, four jet slots, each with its own slot embedding), an event token for the seven high-level features and a class token, computing no pair quantity, reaches a… |
| [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) (baseline) | I006 screen control: BatchNorm MLP, weight decay 2e-2 on al… | screening | completed | supported | 3 runs | `queue/q014-i006-screen.yaml` | At 40 epochs on the full data the control shows the late memorization this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics, peaks at epoch 38 or earlier in every seed and loses more than fo… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
The generated table and figures below read each run's live weights at their best epoch (issue I004), not the kept
EMA-1 that the rule reads: E035's live weights, which decline late in the anneal as the MLP memorizes its training rows
(issue I006), read at best 0.0054 below its kept EMA-1 and E034d's 0.0005 below, so the table's +0.0150 for E034d over
E035 is larger than the rule's +0.010042, which the text quotes.

<!-- labmind:begin results -->
### Screening

The baseline is E035 (I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices, 4…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E035 (baseline) | I006 screen control: BatchNorm MLP, weight deca… | 3 completed | 0.8913 ± 0.0002 | – | 40 | 31m01s |
| E034a | Transformer over the six objects with the high-… | 1 completed | 0.9012 | +0.0099 (one seed, no test) | 10 | 27m49s |
| E034b | Transformer over the six objects with the high-… | 1 completed | 0.9026 | +0.0114 (one seed, no test) | 10 | 27m46s |
| E034c | Transformer over the six objects with the high-… | 1 completed | 0.9028 | +0.0115 (one seed, no test) | 10 | 27m39s |
| E034d | Transformer over the six objects with the high-… | 3 completed | 0.9062 ± 0.0003 | +0.0150 (p < 0.001) | 40 | 1h51m |

The configurations differ in these config keys:

| Configuration | `model.widths` | `model.activation` | `model.init_std.first` | `model.init_std.hidden` | `model.init_std.output` | `model.norm` | `model.dropout_top` | `model.residual` | `optim.lr` | `train.max_epochs` | `train.early_stopping.min_epochs` | `model.init_std` | `model.kind` | `model.width` | `model.depth` | `model.heads` | `model.ffn_mult` | `model.pair_bias` |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| E035 | `[512, 512, 512, 512, 512]` | `silu` | `0.1` | `0.05` | `0.001` | `batch` | `0` | `False` | `0.004` | `40` | `40` | `None` | `None` | `None` | `None` | `None` | `None` | `None` |
| E034a | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.001` | `10` | `10` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |
| E034b | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.002` | `10` | `10` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |
| E034c | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.004` | `10` | `10` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |
| E034d | `None` | `gelu` | `None` | `None` | `None` | `layer` | `None` | `None` | `0.002` | `40` | `40` | `None` | `objformer` | `64` | `4` | `4` | `4` | `None` |

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

### The decision rule
Over seeds 1-3 the kept EMA-1 val AUC is 0.906718 (epoch 33), 0.907030 (epoch 34) and 0.906410 (epoch 34), a mean of
0.906720 ± 0.000310 against E035's 0.896677 ± 0.000119. The gain, +0.010042, is 20 times the rule's 0.0005 and 21 times
twice the pooled seed SD (0.000235): rule 1, supported (Welch t 52.4, p 5.7e-05). The prediction, 0 to +0.0010, was ten
times too low. Only seed 1 shares its first epoch with a rate check, and exactly: its logged training losses, epoch-1
val AUC (0.854553) and weight norms equal those of the 2e-3 check. Sharing it shows no effect: seeds 2-3 average
0.906720 and seed 1 reads 0.906718, and the rule read on seeds 2-3 alone also gives rule 1 (gain +0.010043).

Against E031, read only as registered, the three seeds lie +0.005560 higher (SE over seeds 0.000179, 95% CI +0.004790
to +0.006329; one-sample t 31.07, df 2, p 0.0010). Each seed's paired DeLong difference on the validation rows is
+0.005253 to +0.005872 (z 33.7-37.3), with an SE that carries the rows' sampling only. The compute bar at c = 1.233 is
0.899125; the three-seed mean lies +0.007594 above it and the lowest seed +0.007285. Rule 1 holds and the mean clears
the bar, so by the adoption clause the 40-epoch model may enter E045 as it is, and the 120-epoch run is optional. E045,
the registered final-model selection, reads these outcomes. None of the runs in this report has been evaluated on the
test set.

Stage 1 chose lr 2e-3. After 10 epochs the kept EMA-1 val AUC was 0.901138 at 1e-3, 0.902552 at 2e-3 and 0.902649 at
4e-3; 4e-3's lead of 0.000097 is below 0.0003, so the lower rate was taken. The checks took 165.9-166.9 s per epoch,
under the 270 s condition, and every epoch of every check set a new best for the live weights and the EMA-1: the
10-epoch schedule limited them.

### Learning curves and fit to the training rows
![Learning curves of E034, E041 and E035 over 40 epochs](figures/q018-learning-curves.png)

Figure 1. Learning curves over 40 epochs of E034 (blue), E041 (orange; its own report) and the MLP control E035 (grey),
three seeds each; lines are seed means and bands ± 1 seed SD. (a) Val AUC of the 1-epoch weight EMA, each run's kept
peak a dot. (b) Val AUC minus the run's kept EMA-1 peak from epoch 14, EMA-1 solid and live weights dashed. (c) Running
training BCE (solid; the mean of the epoch's logged batch losses) and live val BCE (dashed). (d) Live val BCE minus
running training BCE, with stage 1's three 10-epoch checks dotted; the numbers are the seed means at epoch 40. Script
`analysis/q018_curves.py`. [PDF](figures/q018-learning-curves.pdf)

The 1-epoch EMA rises to epochs 33-34, where the learning rate is 0.06-0.08 of its peak, and loses 0.00042 ± 0.00001
by epoch 40 (Figure 1a). The drop is the EMA's averaging lead running out as the learning rate reaches its floor: the
lead over the live weights shrinks from +0.00129 to +0.00160 at the peak to +0.00006 to +0.00014 at epoch 40, 3.2 times
the drop, while the live weights gain +0.00090 after the EMA-1 peak (Figure 1b). The live weights peak at epochs 39-40,
and the live val BCE is lowest at epochs 38-40 (Figure 1c). E035's EMA-1 instead peaks at epochs 26-27 and loses
0.00932 ± 0.00045, and its live weights fall 0.00316 over the same span.

At fixed weights, scored in evaluation mode on 500,000 training rows drawn once and on the validation rows
(`analysis/q018_fit_gap.py`), the gap of val BCE over training BCE at the kept EMA-1 is +0.0097 (seeds +0.0094 to
+0.0102), against +0.0216 for E035. From the kept EMA-1 to the final weights the training BCE falls by 0.0018 and the
val BCE rises by 0.0012, so the gap grows by +0.0029; E035's grows by +0.0613. In the logs the running gap stays within
±0.002 until epochs 25-26 and grows by +0.0085 from epoch 30 to 40, against +0.0546 for E035 (Figure 1d). The 40-epoch
runs reach the 2e-3 check's final running training BCE (0.38769) at epochs 29-30 with a running gap of +0.0041 to
+0.0049, about the check's +0.0039 at its epoch 10, so the gap follows how far the training loss has been pushed
rather than the length of the schedule. Within 40 epochs E034 fits its training rows slowly, and the end of the
schedule, not memorization, sets its kept epoch.

### Where the transformer gains
![Validation AUC gain per slice of E034 and E041 over E031](figures/q018-slice-gains.png)

Figure 2. Validation AUC gain per slice over E031 (the mean probability of five E028 MLPs) for single networks at the
kept EMA-1: E034 minus E031 (blue) and E041 minus E031 (orange), each the mean of three seeds with a band (deciles) or
bar (counts) from the lowest to the highest seed; grey squares, E031 minus one E028 network, averaged over the five
networks. Panels: deciles of the seven high-level masses, of jet 1's pT, the summed jet pT, the lepton's pT, the missing
energy and the smallest ΔR between two jets and between the lepton and a jet; the number of jets at the top b-tag level
and with any b-tag; whether the jets are in pT order. Script `analysis/q018_slices.py`.
[PDF](figures/q018-slice-gains.pdf)

E034 is above E031 in all 152 slices of at least 40,000 validation rows and in every seed, with seed-mean gains of
+0.00341 to +0.01047 (Figure 2). The gain is largest where the high-level masses fit the event worst: m_jj deciles 8-9
(+0.00839, +0.01047), m_jjj decile 9 (+0.00916), m_bb deciles 0 and 8 (+0.00757, +0.00834), the lowest jet-1 pT decile
(+0.00827), and events whose leading jet sits in slot 3 or 4 (+0.00795, +0.00930; 37,089 and 10,835 rows). It is
smallest near the W mass, in m_jj deciles 1-5 (+0.0034 to +0.0041). Across the slices it correlates with E031's own
gain over one E028 network (r +0.71). The 10-epoch check's gain over E031 did not follow that pattern (r 0.00 over 104
slices) and was near zero in these regions; from the check to the 40-epoch runs the gain there grew by +0.0060 to
+0.0074 (with no jet at the top b-tag level, from −0.00013 to +0.00627), against +0.0038 to +0.0052 where the check
already gained. At background efficiencies of 0.001, 0.01, 0.1,
0.3 and 0.5 the signal efficiency is +0.0082, +0.0182, +0.0160, +0.0081 and +0.0035 above E031's. The scores are
slightly overconfident (logistic calibration slope 0.966-0.969, ECE 0.0046-0.0047).

![Late decline per slice from the kept 1-epoch EMA to epoch 40](figures/q018-late-decline-slices.png)

Figure 3. Late decline per slice: slice val AUC at epoch 40 minus at the kept EMA-1, mean of three seeds, for the live
weights at epoch 40 (dots) and the 1-epoch EMA at epoch 40 (crosses). (a) E034 (blue) and E041 (orange); (b) E035
(grey) on a scale ten times larger. Slices: all rows, the number of jets at the top b-tag level, and deciles (d0 the
lowest) of m_bb, m_wwbb, m_jjj and the summed jet pT. Script `analysis/q018_slices.py`.
[PDF](figures/q018-late-decline-slices.pdf)

From the kept EMA-1 to the live weights at epoch 40, E034 loses 0.00031-0.00082 per slice (Figure 3), most with no jet
at the top b-tag level (−0.00082) and in m_bb decile 0 (−0.00081), against −0.00042 with two such jets. E035 shows the
same pattern (−0.01656, −0.01676, −0.00800) at twenty times the size.

![Rank correlations between single networks and E031](figures/q018-rank-correlations.png)

Figure 4. Spearman rank correlation of the scores on the 500,000 validation rows between single networks at the kept
EMA-1 (E034 and E041 seeds 1-3, E028 seeds 4-8, E035 seeds 1-3) and E031; white lines separate the groups. Script
`analysis/q018_slices.py`. [PDF](figures/q018-rank-correlations.pdf)

The transformer ranks events differently from the MLPs (Figure 4). The rank correlation is 0.9834 between E034 seeds,
close to the 0.9858 between E028 seeds, but 0.9734 between E034 and E031, 0.9679 with single E028 networks and 0.9639
with E035. The departures from E031 on the logit scale, logit(p) − logit(p_E031), correlate between E034 seeds with
Pearson r +0.69 (E028 seeds −0.22, E035 seeds +0.29): the transformer's difference from the MLPs is systematic, and
seed noise does not account for it.

### Rigor review
Stage 1's 10-epoch result was reviewed on 2026-12-19 and accepted with caveats as a lead, not a result: one seed, a rate
chosen from three on the same rows, a schedule still rising at its end, and a comparison with E031 that was not
registered for the checks. The stage 2 claims (E034 and E041 against E035, the compute bar, E041 minus E034) were
reviewed the same day and accepted with caveats, every number reproduced independently. The same 500,000 validation
rows chose the rate (of three), each run's kept epoch (the best of 40 EMA-1 readouts) and the variant that E045 reads;
the review puts the resulting bias at probably of order 1e-4, small against a gain of 0.010. The comparisons with E031
are validation-only and will not be read on test.

## 5. Discussion and limitations
The transformer and the MLP read the same 28 columns, so the gain comes from how the transformer processes them, and two
measurements locate it. By region, it is largest in the events that the seven given masses describe worst (m_jj far
above the W mass, m_bb away from the Higgs peak, a soft leading jet, a leading jet in a late slot) and smallest where
m_jj lies near the W mass and already separates the classes; the slices locate the gain but do not show what the network
computes there. In time, the MLP starts to memorize its training rows within the 40 epochs and the transformer does not:
the MLP's EMA-1 peaks at epochs 26-27, its fixed-weight gap is +0.0216 there and grows by +0.0613 to epoch 40, while the
transformer's gap is +0.0097 at its kept epoch and grows by +0.0029; its gain over E031 in the hard regions, near zero
after the 10-epoch check, appeared only with the 40-epoch schedule. The prediction failed on the high side: the
published gains over MLPs were measured on 48k-475k training events, and at 10M rows the gain is larger, not smaller.
One cited study is consistent with this without settling it: on ttH multilepton events the message-passing network's
lead over the MLP lay between +0.0108 and +0.0162 at training fractions of 10% to 100% and was largest at 100% (Table
`tab:scaling`(a), means without uncertainties; the 10% and 20% fractions used hyperparameters tuned on 10% of the data,
the others those tuned on 100%), and the authors write that "No architecture saturates at the available sample size"
(Sec. "Data-scaling study") [@Vicenik:2026biy].

The largest threat to validity is selection on the validation rows. The same 500,000 rows chose the learning rate,
each run's kept epoch and the variant E045 reads, and they measure every number above; the rigor review puts the bias
at probably of order 1e-4, against gains of 0.010 over E035 and 0.0056 over E031. Reading the comparison on rows that
chose nothing removes it; E045's registration holds the single test-set evaluation of the model it selects, and the
comparisons with E031 and with E041 stay validation-only. Three seeds are enough for the decision: the gain is 32-52
times the pooled seed SD under every convention tried. Cost depends on the machine: on MPS the transformer takes 3.58
times the MLP's time per epoch for 1.52 times its multiply-adds, and c was measured on this machine only.

Rule 1's 120-epoch run is optional. E034's live weights and 5-epoch EMA peak at epochs 39-40 and its live val BCE is
lowest at epochs 38-40, so a longer schedule could add, but the same run ranks higher for E041, which leads E034 by
+0.002264 at 1.10 times the time per epoch (E041's report). E047 (queue q019) trains E034's and E035's recipes on
fewer training rows, with this screen's three seeds as the 10M-row point, and so tests whether the gain over the MLP
grows with the number of rows.
E046 (planned) measures every azimuth from the lepton's, which makes the transformer invariant to rotations about the
beam axis, and compares the result with these seeds.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i006-control/92e932d6a4-s1` | 1 | completed | 40 | 31m39s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s2` | 2 | completed | 40 | 30m48s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s3` | 3 | completed | 40 | 30m35s | `5013dcac2e` with uncommitted changes | mps |
| `e034-lrcheck-1e-3/2c65c63894-s1` | 1 | completed | 10 | 27m49s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e034-lrcheck-2e-3/8e71e8f048-s1` | 1 | completed | 10 | 27m46s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e034-lrcheck-4e-3/1190a6fccd-s1` | 1 | completed | 10 | 27m39s | `3f3e5ffb3e` with uncommitted changes | mps |
| `e034-objformer/b3446b2f12-s1` | 1 | completed | 40 | 1h50m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e034-objformer/b3446b2f12-s2` | 2 | completed | 40 | 1h51m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e034-objformer/b3446b2f12-s3` | 3 | completed | 40 | 1h51m | `3f3e5ffb3e` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `92e932d6a4` | `configs/modern/i006_control.yaml` | none |
| `2c65c63894` | `configs/modern/e034_lrcheck_1e-3.yaml` | none |
| `8e71e8f048` | `configs/modern/e034_lrcheck_2e-3.yaml` | none |
| `1190a6fccd` | `configs/modern/e034_lrcheck_4e-3.yaml` | none |
| `b3446b2f12` | `configs/modern/e034_objformer.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q018-objformer-screens.yaml
labmind queue run queue/q014-i006-screen.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (9 runs). Hardware: Apple M5, Apple GPU (MPS) (9 runs). 9 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

None of these runs has been evaluated on the test set (22 test-set evaluations in the whole project, from `memory/experiments/test_ledger.jsonl`).
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 6 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Lukáš Viceník, André Sopczak, and Oleksandr Shekhovtsov (2026). *Benchmarking Machine Learning Architectures for ttH Multilepton Signal Sensitivity*. [arXiv:2607.18022](https://arxiv.org/abs/2607.18022). BibTeX key `Vicenik:2026biy`; paper card [arxiv:2607.18022](../../memory/literature/papers/arxiv-2607.18022.md).
- Luc Builtjes, Sascha Caron, Polina Moskvitina, et al. (2022). *Attention to the strengths of physical interactions: Transformer and graph-based event classification for particle physics experiments*. SciPost Phys. 19, 028 (2025). [arXiv:2211.05143](https://arxiv.org/abs/2211.05143). [doi:10.21468/SciPostPhys.19.1.028](https://doi.org/10.21468/SciPostPhys.19.1.028). BibTeX key `Builtjes2022Attention`; paper card [arxiv:2211.05143](../../memory/literature/papers/arxiv-2211.05143.md).
- Peter Onyisi, Delon Shen, and Jesse Thaler (2022). *Comparing Point Cloud Strategies for Collider Event Classification*. Phys. Rev. D 108, 012001 (2023). [arXiv:2212.10659](https://arxiv.org/abs/2212.10659). [doi:10.1103/PhysRevD.108.012001](https://doi.org/10.1103/PhysRevD.108.012001). BibTeX key `Onyisi:2022hdh`; paper card [arxiv:2212.10659](../../memory/literature/papers/arxiv-2212.10659.md).
- Huilin Qu, Congqiao Li, and Sitian Qian (2022). *Particle Transformer for Jet Tagging*. Proceedings of the 39th International Conference on Machine Learning, PMLR 162:18281-18292, 2022. [arXiv:2202.03772](https://arxiv.org/abs/2202.03772). BibTeX key `Qu2022ParticleTF`; paper card [arxiv:2202.03772](../../memory/literature/papers/arxiv-2202.03772.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
- Michael James Fenton, Alexander Shmakov, Hideki Okawa, et al. (2024). *Reconstruction of Unstable Heavy Particles Using Deep Symmetry-Preserving Attention Networks*. Commun Phys 7, 139 (2024). [arXiv:2309.01886](https://arxiv.org/abs/2309.01886). [doi:10.1038/s42005-024-01627-4](https://doi.org/10.1038/s42005-024-01627-4). BibTeX key `Fenton:2023ikr`; paper card [arxiv:2309.01886](../../memory/literature/papers/arxiv-2309.01886.md).
<!-- labmind:end references -->
