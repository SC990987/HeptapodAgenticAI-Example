# Object transformer with ParT pair features as attention biases

<!-- labmind:begin facts -->
This report documents experiment [E041-object-transformer-with-part-pair-featur](../../memory/experiments/E041-object-transformer-with-part-pair-featur.md) (status completed, result supported, stage screening). Its hypothesis, recorded before the runs: E034's transformer over the six objects, with an attention bias per head learned from four features of each object pair (ln ΔR, ln kT, ln z, ln m², massless four-vectors rebuilt from the scaled columns), reaches a kept EMA-1 val AUC at 40 epochs at least 0.0005 above the MLP control E035 (0.89668 ± 0.00012); predicted 0 to +0.0020 over E035 and 0 to +0.0015 over E034, because the seven high-level columns already hold the chosen pair and triple masses.

The primary metric is `val_auc` (higher is better), and models are selected on validation data only. The runs in this report have been evaluated on the test set 3 times.

The tables, figures, reproducibility record and references are generated from the run records and memory by `labmind writeup E041-object-transformer-with-part-pair-featur` (labmind 0.2.0, 2026-12-19); the rest of the text is kept when they are refreshed.
<!-- labmind:end facts -->

## Summary
E041 adds attention biases to E034's transformer over the six HIGGS objects: for each of the 15 object pairs, ParT's
four pair features (ln ΔR, ln k_T, ln z, ln m²), computed from massless four-vectors rebuilt from the input columns,
pass through a small network that adds one bias per head to the attention logits. Screened for 40 epochs on the 10M
training rows at three seeds, its kept 1-epoch weight EMA reached a validation AUC of 0.908984 ± 0.000183, +0.012307
above the MLP control E035 (Welch t 97.7, p 4.8e-07) and +0.002264 above E034 paired by seed (95% CI +0.001505 to
+0.003024), both above the predicted 0 to +0.0020 and 0 to +0.0015. The pair features add no information to the 28
columns, and they gain most where E034 already gains most, in the events that the seven high-level masses describe
worst. The rule gives outcome 1 (supported), and at 1.363 E028 training runs the model lies above the compute bar, so it
may enter the final-model selection E045 as it is. Every number here is on the validation rows that also chose the
learning rate (in E034's checks) and each run's kept epoch, and the rule's decision was made before any test-set
evaluation of these runs. E045's registered selection then chose the mean probability of these three networks as the
final model, whose single test evaluation read 0.911091 ([E045's report](../E045-final-ensemble-q018-s-transformer-seeds/README.md)).

## 1. Question and hypothesis
E034's transformer computes no pair quantity. In the two collider-physics studies below, the largest gains of object
models came from pair quantities computed from the four-vectors and fed to the attention. On four-top events (48k
training events, three runs per model), ParT rose from 0.8236 to 0.8469 AUC, with a three-run spread below 0.0001, when
the pair masses m_ij and distances ΔR_ij entered its attention (Table `table:3_50k`), and for the three models given
pair features (a BDT, ParticleNet and ParT) "the performance was saturated by the inclusion of only" m_ij and ΔR_ij, a
qualitative finding without numbers (Sec. "Pairwise kinematic features based on four-vectors") [@Builtjes2022Attention].
On JetClass (100M training jets), replacing ParT's attention with plain attention lowered the accuracy from 0.861 to
0.849 and the 10-class macro-averaged AUC from 0.9877 to 0.9859 (Table `tab:jet-class`), although, in the authors'
words, "this does not lead to any reduction of information content": the pair features are computed from four-vectors
that the particle inputs already hold [@Qu2022ParticleTF]. ParT's bias embeds four features of each pair of particles a
and b, used as logarithms [@Qu2022ParticleTF]:

$$\Delta = \sqrt{(y_a - y_b)^2 + (\phi_a - \phi_b)^2},\quad k_T = \min(p_{T,a}, p_{T,b})\,\Delta,\quad
z = \frac{\min(p_{T,a}, p_{T,b})}{p_{T,a} + p_{T,b}},\quad m^2 = (E_a + E_b)^2 - \lVert \mathbf{p}_a + \mathbf{p}_b \rVert^2,$$

with $y$ the rapidity, $\phi$ the azimuth, $p_T$ the transverse momentum, $E$ the energy and $\mathbf{p}$ the momentum
3-vector of each particle; $\Delta$ is the ΔR of this report.

Three properties of HIGGS limit the transfer. The seven high-level columns already hold physically chosen pair and
triple masses. The UCI columns give pT and η only up to per-column factors, so pair masses and k_T are off by per-slot
factors (constants on the log scale, which a learned bias can absorb), and ΔR depends on the inferred η scale. And the
file has no jet masses, so the four-vectors are massless. The prediction, written on 2026-12-18 before any code: a kept
EMA-1 val AUC 0 to +0.0020 above E035 and 0 to +0.0015 above E034.

The rule is E034's (E034's report, section 1): 40 epochs on the full training rows, seeds 1-3, at the rate that E034's
three-point check selects, against E035 (kept EMA-1 val AUC 0.89668 ± 0.00012), with the gain defined as the mean kept
EMA-1 val AUC minus E035's. (1) Gain ≥ 0.0005 and more than twice the pooled seed SD: supported, and a 120-epoch run at
three seeds follows, adopted only under the compute bar. (2) Gain below 0.0002, or negative: refuted. (3) Otherwise
inconclusive. Reported outside the rule: E041 minus E034 by Welch's test over seeds (the pair features' own
contribution), the time per epoch against E035's, and the inference cost. The amendment of 2026-12-19, registered
after the screen started and before any of its results was read, added the read-only comparison with E031, the compute
bar at the measured c and the adoption clause, as for E034.

## 2. Method
Data, splits, base model and training recipe are E034's ([E034's
report](../E034-transformer-over-the-six-objects-with-th/README.md), section 2): the project's paper protocol, with
training rows [0, 10M) and 500,000 validation rows [10M, 10.5M), the size of the paper's validation set
[@Baldi2014Searching]; eight tokens of width 64 (class token, event token, lepton, missing energy, four jets with slot
embeddings) and four pre-norm blocks with four heads; AdamW with weight decay 2e-2, batch 1,024, a 40-epoch cosine with
one warm-up epoch and a floor of 1e-5, and the 1-epoch weight EMA kept at its best val AUC. The learning rate, 2e-3, is
the one E034's 10-epoch checks selected on the same validation rows; E041 had no rate check of its own. Seeds 1-3 share
their initialization seed and data order with E034's seeds of the same number, which pairs the two screens by seed, but
no E041 run shares its first epoch with a check: seed 1's first logged training loss is 0.5795, against 0.5860 for the
2e-3 check and E034's seed 1, and its epoch-1 val AUC 0.8775 against 0.8546. The screen ran on 2026-12-19 in queue q018,
between E034's seeds, one run at a time on the Apple M5's GPU (MPS), from commit 3f3e5ff with no change under `src/`
(`configs/modern/e041_objformer_pairs.yaml`).

The pair bias (`model.pair_bias`, `src/higgs/objformer.py`) is computed for the 15 pairs of the six objects from
massless four-vectors rebuilt from the scaled columns. Azimuths are $\phi = (x - c)\,\pi / h$, with $c$ and $h$ each
column's centre and half-range. Pseudorapidities are $\eta = x\,e / \max|x|$ per column, with the edge $e = 3.0$ for the
jets and 2.5 for the lepton. Both edges were measured on training rows [0, 1M) before any run
(`analysis/e041_eta_scale_check.py`): at $e = 3.00$ the massless mass of the two b-tagged jets equals m_bb up to one
constant per jet pair (interquartile range of the log ratio 0.0002-0.0003, against 0.058-0.100 at $e = 2.5$), and with
the lepton at 2.5 and the jets at 3.0, 0-3 events per million per jet slot have the lepton within ΔR 0.399 of that
jet, against 2,183-2,655 per million with the jets at 2.5. The jets' pT are brought to m_bb's unit by fitted factors
(0.86241, 0.62746, 0.44982 and 0.32459 for jets 1-4); the lepton's and the missing energy's pT units are known only as a product,
so pairs with them keep a constant of their own on the log scale. For massless four-vectors the rapidity equals η and
$m^2 = 4\,p_{T,a}\,p_{T,b}\,(\sinh^2(\Delta\eta/2) + \sin^2(\Delta\phi/2))$. Pairs with the missing energy, which has
no η, use $|\Delta\phi|$ in place of ΔR and the transverse mass $m_T^2 = 4\,p_T\,E_T^{\mathrm{miss}}\,\sin^2(\Delta\phi/2)$
in place of $m^2$. Logarithms are floored at 1e-8, and the four features are standardized with constants measured on
training rows [0, 1M) (`analysis/e041_pair_units.py`, which checks every constant against the module's).

A network 4 → 64 → 64 → 4 with GELU maps each pair's standardized features to one bias per head. The bias is symmetric
in the pair, zero on the diagonal and for the class and event tokens, and added to the attention logits,
$\mathrm{softmax}(QK^\top/\sqrt{d_k} + U)\,V$, with the same $U$ in all four blocks, as in ParT [@Qu2022ParticleTF]. ParT
embeds its pair features with a four-layer pointwise network of (64, 64, 64, 8) channels, with GELU and batch
normalization in between, for its 8 heads [@Qu2022ParticleTF]. With its last layer zeroed the model equals E034
(`tests/test_objformer.py`). It has 206,597 parameters and costs 1.6804M multiply-adds per event, 1.045 times E034's
and 1.59 times one 5x512 MLP's. The network computes physics quantities from the input columns (pair masses, ΔR, k_T
and z); TASK.md admits such models, since they add no input column, and requires their reports to say so.

An epoch took 180.8 s (median; seeds 179.6, 187.2 and 180.7 s), 3.93 times E035's 46.0 s and 1.097 times E034's
164.8 s. The mean session time, 7,388.4 s, is c = 1.363 E028 training runs (seeds 1.325, 1.430 and 1.334). Nine of
seed 2's epochs took 206-236 s against about 180 s, at times when other jobs ran on the machine's CPU; at the pace of
seeds 1 and 3, c is about 1.33, which changes no decision. E034's rate checks (0.92 E028 runs) are not counted in c.
Scoring costs more than the multiply-adds suggest: on the CPU at three threads, with other jobs running, scoring the
500,000 validation rows in E033's eight symmetry copies took 435-509 s per E041 network against 46-54 s per E028
network, about 9.7 times, for 1.59 times the multiply-adds per event (`seconds` in
`runs/_e045_sym8/<run>/val@ema1_best_sym8.json`).

## 3. Experiments
E041 is the 40-epoch screen at lr 2e-3 (seeds 1-3, queue q018); E035 is the control (seeds 1-3, queue q014). E034's
screen, against which the pair features' contribution is measured, ran in the same queue (E034's report).

<!-- labmind:begin experiments -->
| Experiment | Title | Stage | Status | Result | Runs | Queue | Hypothesis |
| :-- | :-- | :-- | :-- | :-- | --: | :-- | :-- |
| [E041](../../memory/experiments/E041-object-transformer-with-part-pair-featur.md) | Object transformer with ParT pair features as attention bia… | screening | completed | supported | 3 runs | `queue/q018-objformer-screens.yaml` | E034's transformer over the six objects, with an attention bias per head learned from four features of each object pair (ln ΔR, ln kT, ln z, ln m², massless four-vectors rebuilt from the scaled columns), reaches a kept… |
| [E035](../../memory/experiments/E035-i006-screen-control-batchnorm-mlp-weight.md) (baseline) | I006 screen control: BatchNorm MLP, weight decay 2e-2 on al… | screening | completed | supported | 3 runs | `queue/q014-i006-screen.yaml` | At 40 epochs on the full data the control shows the late memorization this screen measures: the 1-epoch EMA, read with re-estimated BatchNorm statistics, peaks at epoch 38 or earlier in every seed and loses more than fo… |

Each decision rule is written in the experiment record (linked above), before the runs.
<!-- labmind:end experiments -->

## 4. Results
The generated table and figures below read each run's live weights at their best epoch (issue I004), not the kept
EMA-1 that the rule reads: E035's live weights, which decline late in the anneal as the MLP memorizes its training rows
(issue I006), read at best 0.0054 below its kept EMA-1 and E041's 0.0010 below, so the table's +0.0167 for E041 over
E035 is larger than the rule's +0.012307, which the text quotes.

<!-- labmind:begin results -->
### Screening

The baseline is E035 (I006 screen control: BatchNorm MLP, weight decay 2e-2 on all weight matrices, 4…). Each value is the mean ± sample standard deviation over seeds of a run's best `val_auc`, the checkpoint that model selection keeps. Δ is the difference from the baseline mean, with Welch's two-sided p-value where both sides have at least two seeds.

| Configuration | Experiment | Runs | val_auc | Δ vs. baseline | Epochs | Time per run |
| :-- | :-- | :-- | --: | --: | --: | --: |
| E035 (baseline) | I006 screen control: BatchNorm MLP, weight deca… | 3 completed | 0.8913 ± 0.0002 | – | 40 | 31m01s |
| E041 | Object transformer with ParT pair features as a… | 3 completed | 0.9080 ± 0.0002 | +0.0167 (p < 0.001) | 40 | 2h03m |

E041 differs from the baseline E035 in `model.widths` (`None` instead of `[512, 512, 512, 512, 512]`), `model.activation` (`gelu` instead of `silu`), `model.init_std.first` (`None` instead of `0.1`), `model.init_std.hidden` (`None` instead of `0.05`), `model.init_std.output` (`None` instead of `0.001`), `model.norm` (`layer` instead of `batch`), `model.dropout_top` (`None` instead of `0`), `model.residual` (`None` instead of `False`), `optim.lr` (`0.002` instead of `0.004`), `model.init_std` (`None` instead of `None`), `model.kind` (`objformer` instead of `None`), `model.width` (`64` instead of `None`), `model.depth` (`4` instead of `None`), `model.heads` (`4` instead of `None`), `model.ffn_mult` (`4` instead of `None`), and `model.pair_bias.widths` (`[64, 64]` instead of `None`).

![Screening: val_auc by epoch](figures/screening-auc-curves.png)

Screening: `val_auc` by epoch. Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist). [PDF](figures/screening-auc-curves.pdf)

![Screening: comparison of configurations](figures/screening-comparison.png)

Screening: `val_auc` by configuration. Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over seeds; the dashed line marks the baseline mean (grey). [PDF](figures/screening-comparison.pdf)

The table is also available as [CSV](tables/screening.csv), [Markdown](tables/screening.md) and [LaTeX](tables/screening.tex).
<!-- labmind:end results -->

### The decision rule
Over seeds 1-3 the kept EMA-1 val AUC is 0.909184 (epoch 30), 0.908943 (epoch 31) and 0.908825 (epoch 30), a mean of
0.908984 ± 0.000183 against E035's 0.896677 ± 0.000119. The gain, +0.012307, is 25 times the rule's 0.0005 and 40 times
twice the pooled seed SD (0.000154): rule 1, supported (Welch t 97.7, p 4.8e-07). The prediction, 0 to +0.0020, was
six times too low. Against E031, read only as registered, the seeds lie +0.007824 higher (SE over seeds 0.000106, 95%
CI +0.007370 to +0.008278; one-sample t 74.15, df 2, p 1.8e-04), and each seed's paired DeLong difference on the
validation rows is +0.007667 to +0.008026 (z 46.7-48.6), an SE that carries the rows' sampling only. The compute bar
at c = 1.363 is 0.899317; the mean lies +0.009667 above it and the lowest seed +0.009508, so by the adoption clause the
40-epoch model may enter E045 as it is, and the 120-epoch run is optional. E045, the registered final-model selection,
reads these outcomes. This report uses validation rows only; the test-set evaluations listed under Reproducibility came
after its decision and are not used here.

The pair features' own contribution, E041 minus E034, is +0.002264 by Welch's test over seeds (SE 0.000208, df 3.24,
95% CI +0.001630 to +0.002898, p 0.0012). Paired by seed it is +0.002465, +0.001912 and +0.002415 (SE 0.000177, 95% CI
+0.001505 to +0.003024, paired t 12.83, df 2, p 0.006), and each seed pair's paired DeLong difference on the validation
rows has z 14.4-18.7. The contribution exceeds the predicted 0 to +0.0015. It is a validation-only comparison and will
not be read on test.

### Learning curves and fit to the training rows
![Learning curves of E034, E041 and E035 over 40 epochs](figures/q018-learning-curves.png)

Figure 1. Learning curves over 40 epochs of E041 (orange), E034 (blue) and the MLP control E035 (grey), three seeds
each; lines are seed means and bands ± 1 seed SD. (a) Val AUC of the 1-epoch weight EMA, each run's kept peak a dot.
(b) Val AUC minus the run's kept EMA-1 peak from epoch 14, EMA-1 solid and live weights dashed. (c) Running training
BCE (solid; the mean of the epoch's logged batch losses) and live val BCE (dashed). (d) Live val BCE minus running
training BCE, with E034's three 10-epoch rate checks dotted; the numbers are the seed means at epoch 40. Script
`analysis/q018_curves.py`. [PDF](figures/q018-learning-curves.pdf)

E041 learns faster than E034 from the first epoch (live val AUC 0.8771 against 0.8547 after epoch 1, seed means), and
its 1-epoch EMA peaks three epochs earlier, at epochs 30-31, where the learning rate is 0.13-0.16 of its peak (Figure
1a). The EMA-1 then loses 0.00101 ± 0.00006 by epoch 40: its averaging lead over the live weights shrinks by 1.9 times
that amount as the learning rate reaches its floor, while the live weights gain +0.00090 after the EMA-1 peak (Figure
1b). Unlike E034, E041 starts to fit its training rows in its last epochs: the live val BCE is lowest at epoch 36 in all
three seeds and rises by +0.00048 ± 0.00027 to epoch 40 while the running training BCE falls a further 0.0030 (Figure
1c). The effect is small next to E035's, whose live val BCE rises by 0.01713 ± 0.00143 after its minimum at epochs
28-30.

At fixed weights, scored in evaluation mode on 500,000 training rows drawn once and on the validation rows
(`analysis/q018_fit_gap.py`), the gap of val BCE over training BCE is +0.0093 at the kept EMA-1 (E034 +0.0097, E035
+0.0216) and grows by +0.0064 to the final weights (E034 +0.0029, E035 +0.0613), which read 0.0011 val AUC below the
kept EMA-1. In the logs the running gap stays within ±0.002 until epochs 21-23 and grows by +0.0094 from epoch 30 to 40
(E034 +0.0085, E035 +0.0546; Figure 1d). At equal running training BCE (0.38769, the 2e-3 check's value at its epoch 10,
reached by E041 at epochs 22-23 and by E034 at epochs 29-30), E041's running gap is +0.0011 to +0.0039 and E034's
+0.0041 to +0.0049: the pair features lower the val BCE reached for a given training BCE.

### Where the pair features gain
![Validation AUC gain per slice of E034 and E041 over E031](figures/q018-slice-gains.png)

Figure 2. Validation AUC gain per slice over E031 (the mean probability of five E028 MLPs) for single networks at the
kept EMA-1: E041 minus E031 (orange) and E034 minus E031 (blue), each the mean of three seeds with a band (deciles) or
bar (counts) from the lowest to the highest seed; grey squares, E031 minus one E028 network, averaged over the five
networks. Panels: deciles of the seven high-level masses, of jet 1's pT, the summed jet pT, the lepton's pT, the missing
energy and the smallest ΔR between two jets and between the lepton and a jet; the number of jets at the top b-tag level
and with any b-tag; whether the jets are in pT order. Script `analysis/q018_slices.py`.
[PDF](figures/q018-slice-gains.pdf)

E041 is above E031 in all 152 slices of at least 40,000 validation rows and in every seed, with seed-mean gains of
+0.0049 to +0.0143 (Figure 2). The gain is largest where the high-level masses fit the event worst: m_jj deciles 8-9
(+0.01260, +0.01431), m_jjj decile 9 (+0.01224), m_bb deciles 0 and 8 (+0.01103, +0.01137), the lowest jet-1 pT decile
(+0.01102), the smallest jet-jet ΔR decile (+0.01077), and a leading jet in slot 3 or 4 (+0.01085, +0.01244). It is
smallest near the W mass, in m_jj deciles 1-4 (+0.0049 to +0.0056), where E031 already reads 0.908-0.929. E041 minus
E034 is positive in all 152 slices for every seed pair (+0.00115 to +0.00420). It is largest at m_jj deciles 8-9
(+0.00420, +0.00384), m_bb deciles 0, 1 and 9 (+0.00346, +0.00398, +0.00335) and with no jet at the top b-tag level
(+0.00339, against +0.00189 with two), and smallest at the W peak (m_jj decile 2, +0.00115) and the Higgs peak (m_bb
decile 5, +0.00146). Across the slices it correlates with E034 minus E031 (r +0.59) and with E031's gain over one E028
network (r +0.73).

The slices give no sign that the biases gain by supplying the W candidate's mass. Among events with two jets at the top b-tag level and two
untagged, m_jj is the untagged pair's mass only when jet 1 is a b-jet (E041's record, Setup), yet the gain over E034 is
no larger where it is not: +0.00167, +0.00175 and +0.00219 with the b-jets in slots 2-3, 2-4 and 3-4, against
+0.00275, +0.00162 and +0.00128 in slots 1-2, 1-3 and 1-4. At background efficiencies of 0.001, 0.01, 0.1, 0.3 and 0.5
the signal efficiency is +0.0117, +0.0220, +0.0227, +0.0120 and +0.0051 above E031's and +0.0035, +0.0037, +0.0067,
+0.0039 and +0.0016 above E034's. The val BCE is 0.3791-0.3799 (E034 0.3834-0.3846), and the scores are slightly
overconfident (logistic calibration slope 0.967-0.970, ECE 0.0042-0.0047).

![Late decline per slice from the kept 1-epoch EMA to epoch 40](figures/q018-late-decline-slices.png)

Figure 3. Late decline per slice: slice val AUC at epoch 40 minus at the kept EMA-1, mean of three seeds, for the live
weights at epoch 40 (dots) and the 1-epoch EMA at epoch 40 (crosses). (a) E041 (orange) and E034 (blue); (b) E035
(grey) on a scale ten times larger. Slices: all rows, the number of jets at the top b-tag level, and deciles (d0 the
lowest) of m_bb, m_wwbb, m_jjj and the summed jet pT. Script `analysis/q018_slices.py`.
[PDF](figures/q018-late-decline-slices.pdf)

From the kept EMA-1 to the live weights at epoch 40, E041 loses most with no jet at the top b-tag level (−0.00196) and
in m_bb decile 0 (−0.00203), against −0.00083 with two such jets (Figure 3). E034 (−0.00082, −0.00081, −0.00042) and
E035 (−0.01656, −0.01676, −0.00800) show the same pattern, E035's 8-10 times E041's and 20 times E034's. These are
also the slices where averaging MLP seeds gains most (E031 over one network: +0.00358 with no jet at the top b-tag
level, +0.00397 in m_bb decile 0).

![Rank correlations between single networks and E031](figures/q018-rank-correlations.png)

Figure 4. Spearman rank correlation of the scores on the 500,000 validation rows between single networks at the kept
EMA-1 (E034 and E041 seeds 1-3, E028 seeds 4-8, E035 seeds 1-3) and E031; white lines separate the groups. Script
`analysis/q018_slices.py`. [PDF](figures/q018-rank-correlations.pdf)

E041's seeds rank the validation events alike (rank correlation 0.9862 between seeds; E028 seeds 0.9858) and
differently from the MLPs: 0.9698 with E031, 0.9643 with single E028 networks and 0.9598 with E035 (Figure 4). E041 and
E034 correlate at 0.9801-0.9802 whether or not they share a seed, so the shared initialization seed and data order do
not make them err alike. The departures from E031 on the logit scale, logit(p) − logit(p_E031), correlate between
E041 seeds with Pearson r +0.78 (E034 seeds +0.69, E028 seeds −0.22): the difference from the MLPs belongs to the
architecture.

### Rigor review
The claims of this report (E041 against E035, the compute bar, E041 minus E034) and E034's were reviewed on 2026-12-19
and accepted with caveats, every number reproduced independently. The same 500,000 validation rows chose the rate (in
E034's checks, of three), each run's kept epoch (the best of 40 EMA-1 readouts) and the variant that E045 reads; the
review puts the resulting bias at probably of order 1e-4, small against the gains of 0.0123 over E035 and 0.0023 over
E034. E041 minus E034 and the comparisons with E031 are validation-only. The review's other caveats (the inherited
rate, the measured scoring time, seed 2's slow epochs) are stated in section 2.

## 5. Discussion and limitations
The 15 pair features add no information to the 28 columns, from which they are computed. They change how directly the
network can use pair kinematics: the bias puts the angular distance, k_T, momentum share and mass of every object pair
into the attention logits of every block, the first included, whereas E034 has to compute any such quantity from its
token embeddings. ParT's authors read their ablation the same way, as "an efficient exploitation of the particle kinematic
information using the P-MHA" [@Qu2022ParticleTF]. The measurements here agree with that reading without proving it:
E041 learns faster from the first epoch, reaches a lower val BCE at equal training BCE, and gains most in the slices
where E034 already gains most, while the b-pair classes show no gain from a better W-candidate mass. The pair features'
contribution, +0.002264, is 23% of the plain transformer's gain over E035 (+0.010042). E041 also starts to fit its
training rows in its last epochs (live val BCE up from epoch 36, fixed-weight gap +0.0064 after the kept EMA-1), at a
tenth of the MLP's rate; the kept EMA-1 comes before it and loses nothing to it.

The largest threat to validity is, as for E034, selection on the validation rows. They chose E034's learning rate,
which E041 inherited without a check of its own, each run's kept epoch and the variant that E045 reads, and they
measure every number here. The rigor review puts the bias at probably of order 1e-4: small against the gain of 0.0123
over E035, but about a twentieth of the 0.0023 over E034, which is the more exposed comparison and stays
validation-only. Reading a comparison on rows that chose nothing removes the threat; E045's registration holds the
single test-set evaluation of the model it selects. A second limitation is the inferred units. The jets' η scales
and pT units are fitted from the file, but the lepton's and the missing energy's pT units are known only as a product,
so pairs with them carry a constant of their own on the log scale, and their k_T and z take the minimum of two pT in
different units; pairs with the missing energy use transverse quantities only. How much this costs is not measured.

Rule 1's 120-epoch run is optional. If it is tried, the curves predict that the extra epochs go into fitting the
training rows (the live val BCE turned up after epoch 36), so the fixed-weight gap and the epoch of the live val BCE
minimum should be registered beside the kept EMA-1. Ablations of the bias are cheap to screen: m_ij and ΔR_ij alone,
which saturated the performance of the BDT, ParticleNet and ParT in [@Builtjes2022Attention] (the features tried there
included ParT's four), and no bias on pairs with the missing energy, whose features are the least certain. E046 (planned
on E034) measures every azimuth from the lepton's; since E041 leads E034, the same change on top of E041's pair biases
is the variant that could raise the best single network.

## Reproducibility
<!-- labmind:begin provenance -->
Each run directory (`runs/<run id>/`, kept out of git) holds the run's exact config (`config.yaml`), its environment record (`meta.json`), its metrics and its checkpoints; `memory/experiments/runs.jsonl` keeps one compact record per run in git.

### Runs

| Run | Seed | State | Epochs | Training time | Code (git) | Device |
| :-- | --: | :-- | --: | --: | :-- | :-- |
| `i006-control/92e932d6a4-s1` | 1 | completed | 40 | 31m39s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s2` | 2 | completed | 40 | 30m48s | `5013dcac2e` with uncommitted changes | mps |
| `i006-control/92e932d6a4-s3` | 3 | completed | 40 | 30m35s | `5013dcac2e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s1` | 1 | completed | 40 | 1h59m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s2` | 2 | completed | 40 | 2h09m | `3f3e5ffb3e` with uncommitted changes | mps |
| `e041-objformer-pairs/da6f2828b5-s3` | 3 | completed | 40 | 2h00m | `3f3e5ffb3e` with uncommitted changes | mps |

### Configurations

| Config hash | Config file | Overrides |
| :-- | :-- | :-- |
| `92e932d6a4` | `configs/modern/i006_control.yaml` | none |
| `da6f2828b5` | `configs/modern/e041_objformer_pairs.yaml` | none |

### Re-running the experiments

Run ids are functions of config and seed, so in a clone at the recorded commit these commands re-create the runs; finished runs are skipped.

```
labmind queue run queue/q018-objformer-screens.yaml
labmind queue run queue/q014-i006-screen.yaml
```

### Software and hardware

Software: Python 3.14.3, numpy 2.4.4, pandas 3.0.2, pyyaml 6.0.3, scikit-learn 1.8.0, scipy 1.17.1, torch 2.11.0 (6 runs). Hardware: Apple M5, Apple GPU (MPS) (6 runs). 6 runs started from a working tree with uncommitted changes; each of those run directories holds the exact diff as `code.diff`.

### Test-set evaluations

These runs account for 3 of the project's 22 test-set evaluations, recorded in `memory/experiments/test_ledger.jsonl`:

| When (UTC) | Run | Split | Reason | Metrics |
| :-- | :-- | :-- | :-- | :-- |
| 2026-12-20 04:52 | `e041-objformer-pairs/da6f2828b5-s1` | test | E045's registered test evaluation of the chosen final model… | auc 0.9093, discovery_z 7.7148 |
| 2026-12-20 04:53 | `e041-objformer-pairs/da6f2828b5-s2` | test | E045's registered test evaluation of the chosen final model… | auc 0.9090, discovery_z 7.6901 |
| 2026-12-20 04:54 | `e041-objformer-pairs/da6f2828b5-s3` | test | E045's registered test evaluation of the chosen final model… | auc 0.9091, discovery_z 7.7379 |
<!-- labmind:end provenance -->

## References
<!-- labmind:begin references -->
The text cites 3 papers, listed in order of first citation; every entry comes from a paper card, and the BibTeX entries are in [references.bib](references.bib).

- Luc Builtjes, Sascha Caron, Polina Moskvitina, et al. (2022). *Attention to the strengths of physical interactions: Transformer and graph-based event classification for particle physics experiments*. SciPost Phys. 19, 028 (2025). [arXiv:2211.05143](https://arxiv.org/abs/2211.05143). [doi:10.21468/SciPostPhys.19.1.028](https://doi.org/10.21468/SciPostPhys.19.1.028). BibTeX key `Builtjes2022Attention`; paper card [arxiv:2211.05143](../../memory/literature/papers/arxiv-2211.05143.md).
- Huilin Qu, Congqiao Li, and Sitian Qian (2022). *Particle Transformer for Jet Tagging*. Proceedings of the 39th International Conference on Machine Learning, PMLR 162:18281-18292, 2022. [arXiv:2202.03772](https://arxiv.org/abs/2202.03772). BibTeX key `Qu2022ParticleTF`; paper card [arxiv:2202.03772](../../memory/literature/papers/arxiv-2202.03772.md).
- Pierre Baldi, Peter Sadowski, and Daniel Whiteson (2014). *Searching for Exotic Particles in High-Energy Physics with Deep Learning*. Nature Communications 5, 4308 (2014). [arXiv:1402.4735](https://arxiv.org/abs/1402.4735). [doi:10.1038/ncomms5308](https://doi.org/10.1038/ncomms5308). BibTeX key `Baldi2014Searching`; paper card [arxiv:1402.4735](../../memory/literature/papers/arxiv-1402.4735.md).
<!-- labmind:end references -->
