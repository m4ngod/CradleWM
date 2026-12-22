# Reading the aggregate results

## Stage 30 · Learning from the challenge

[Primary paired contrasts](../research/stage30/expected/main/primary.csv) · [All conditions](../research/stage30/expected/main/summary.csv) · [Per design](../research/stage30/expected/main/per_design.csv) · [Rule histories](../research/stage30/expected/main/lineage.csv) · [Supplementary Table S1](../research/stage30/Table-S1.pdf)

The primary metric is recipient endpoint MAE after local choice. Lower is better. The 432 dynamic trials span 72 settings with six repetitions each. For the three direct comparisons, gain is comparison MAE minus targeted editable MAE. The two additional interactions equal the corresponding direct comparisons because the frozen predictions agree. Each of the five intervals uses percentile tails of .005 within the fixed designs. The secondary contrasts use unadjusted 95% intervals.

For targeted editing, 430 proposals showed input-dependent memory, 273 won selection, 214 were adopted and 174 cleared the two margins at both instruments. The broader count of 245 includes gains achieved by original or instantaneous rules. The [guide](../research/stage30/README.md) defines each column and separates development from confirmation.

## Prior studies

For Stage 25, see [state and transfer summaries](../research/stage25/summary.json), [adjusted comparisons](../research/stage25/contrasts.csv), [the direction experiment](../research/stage25/direction.json) and [fresh replication](../research/stage25/replication.json). The [destination decomposition](../research/stage25/diagnosis.json) is post hoc. The six-family study and the earlier three-family benchmark use different fits.

For the earlier 21 December update, see the [study index](../research/studies.md), [Stage 24 planned contrasts](../research/stage24/results/primary.csv), [family summaries](../research/stage24/results/summary.csv) and [conditional experiment replay](../research/stage24/results/conditional.csv).

For the December 20 update see the [program studies and paper source](../paper/README.md), [equal-count location comparison](../paper/matched/means.csv) and [Stage 11–13 evidence guide](../research/README.md). These experiments use different outcome definitions. The 25.7%, 42.6% and 76.9% reductions in the motion study use the **matched** JEPA column as denominator. The trajectory predictor is reported separately.

The original tables cover three simulation protocols. The visual planning extension is described below. A brake trial measures a continuous velocity history. A learning or alignment trial measures a pair of commands built from an action alphabet. Comparing a millimetre score to a normalized error or counting a pair as one physical history gives a misleading comparison.

| File | Start with these rows | Question |
| --- | --- | --- |
| [brakes.csv](brakes.csv) | `validation`, `memory`, `all` | Which predictor makes better use of eight support pairs? |
| [learning.csv](learning.csv) | `UV` or `WX`, then `pairs` and `ordinary` | How much did each method measure and how well did it predict? |
| [allocation.csv](allocation.csv) | Compare the four assignments within a block | Does matching stop times to objects help? |
| [mechanisms.csv](mechanisms.csv) | `WX`, `blind`, across all four tests | Where does length transfer fail? |
| [alignment.csv](alignment.csv) | `YZ`, `recent`, then each individual mechanism | Does calibrating on longer commands help at a fixed action count? |

All tables contain aggregates. Multiple rows can refer to the same objects. Point estimates and gaps were calculated before rounding to six decimals. Intervals with `lo95` and `hi95` are pointwise percentile intervals from 20,000 paired bootstrap draws over whole command pools. They condition on the chosen simulator families and trained checkpoints. An empty field means no estimate was supplied. All challenge mechanisms were tested internally.

## Continuous brakes

Each domain uses 12 pools. The upper limit is eight warm-up paths, eight fitting pairs and four fresh review pairs. Error is mean absolute error (MAE) in the predicted difference in coast distance at 240 ms. Each object has 40 scored pairs split equally between `matched` and `shifted`. The latter changes both the release condition and waveform distribution. The `all` row includes both. Adoptions refer to the entire encounter. The `memory` group aggregates all memory-bearing mechanisms. Controls appear separately.

- `replay` revisits previously scored cohorts. `rep1` and `rep2` use new draws of the four latched mechanisms.
- `validation` evaluates the frozen bounded-memory extension on new draws from three known domains. `supplement` adds a wet brake band and a rectifying generator after validation.
- `minus_reference_mm` is the row's MAE minus the named reference MAE. A positive gap favors the reference. The two Bonferroni columns cover the nine primary validation gaps across three domains and the three comparators `continuous`, `jepa` and `jepa_gp`. The percentile tails are 0.025/9 and 1 minus 0.025/9.
- `cwm1` is the original recurrence. `continuous` uses contrasts and centered levels. `bounded` extends that reader. `omit_*` drops one new group. `new_only` drops the original library. `difference_only` discards levels. `always_levels` assumes no shared drift. `fixed_cwm` and `continuous_fixed` use a fixed design.
- `jepa` is a task-trained trajectory ensemble. `jepa_C` uses CWM's selected paths. These trajectory models receive 12 samples per measured path. `jepa_gp` and `gru_gp` use frozen features with CWM's paths, scalar endpoints, observation solver and review rule. `waveform_gp` uses the command waveform. `zero` always predicts zero contrast.

For example, validation on latched brakes gives 2.378907 mm for the bounded reader versus 2.359020 mm for its predecessor. The increase persists after multiplicity correction. The same reader improves over both neural comparators in that domain. Inspect the release strata separately for reversals.

Additional checks for the published tables are given here so they can be distinguished from the adoption counts.

| Validation domain | Control objects | Initial alarms | Adoptions | Pools won vs continuous | Pools won vs trajectory JEPA | Pools won vs matched JEPA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 768 | 87 | 0 | 12/12 | 12/12 | 12/12 |
| Latched | 768 | 5 | 0 | 0/12 | 12/12 | 12/12 |
| Evolving contact | — | — | — | 12/12 | 12/12 | 12/12 |

Pool wins compare the bounded reader on memory-bearing objects. The first three columns concern the negative controls only.

## Experiment management

Each single-letter draw has 12 pools. Two-letter rows pool both draws. U/V have six objects per pool per condition, W/X and Y/Z have four. U/V used 3,168 objects and W/X used 2,496. The revised W/X design followed inspection of U/V.

| Block | Composition |
| --- | --- |
| `controlled` | Eight combinations of older-history dependence (M), recent interaction (E) and observation drift (O). In the mechanism table, `short` means none and `all` means all three. |
| `known` | Ten previously studied systems |
| `new` in U/V, `seen` thereafter | Backlash, transport delay, interferometry and limiting |
| `blind` in W/X, `recent` in Y/Z | Echo, inventory, rebound and a cumulative flow meter |

Prediction scores are within-family MAE divided by the MAE of the zero-contrast forecast, then averaged equally across families. Lower is better. A score above one loses to zero. `ordinary` has 32 new four-action pairs. `shared` has 24 common-continuation pairs. `six` and `eight` have 24 longer pairs each. Length also changes duration and total input.

- `managed` uses the primary U/V controller or its W/X revision. The latter starts with broader coverage. `original` in W/X reruns the U/V policy. `dictionary` adds order-insensitive and aggregate-path features before changing the opening design.
- Numeric suffixes 24, 28 and 32 denote fixed pair counts on the indicated acquisition path. `cover` uses a separate broad design. `fixed` continues the U/V opening without sensor feedback. `same_cost_fixed` and `same_cov` use each object's managed length. `mix`, `fixed_mix` and `coverage_mix` use the best retrospective global interpolation of the respective three lengths at the same mean cost. `fixed_shuffled` uses the fixed design with randomly reassigned lengths.
- `guard` and `joint` are earlier coverage readers. `soft` uses diagnostic weighting and drift averaging. `same_jepa` receives the same actions, endpoint readings and length as CWM. `j24`, `j28` and `j32` use fixed lengths along that path. `jcover` uses 32 broad-coverage pairs. This comparator was trained on 614,400 synthetic episodes with a scalar-derived embedding target. It differs from the trajectory ensemble above. The same input at evaluation does not imply equal training priors.
- `pairs` reports mean pair counts. Stop frequencies and saved fractions range from zero to one. The default cost is 0.004 per pair. `high_cost` uses 0.008. `fixed_cost_risk_minus_managed` uses relative error plus cost and compares to the best fixed length in hindsight.
- `exact` requires all three decisions to be correct. `first` precedes follow-up, `stage4` is the preceding diagnostic policy and `structure` assumes a two-block response. `null` measures any alarm on intact controls. `balanced` and `O_BA` denote balanced accuracy. `O_false` is the false positive rate. `follow` gives fractions and `checks_*` gives counts of individual decisions. M/E ground truth exists only in the controlled block.
- Prediction gaps subtract the named managed or full-budget prediction error. `ordinary_gain` reports the original error minus the dictionary error, dictionary minus revised opening, or full-budget JEPA minus revised CWM for the indicated comparison. Positive `exact_gain` means higher complete-set accuracy.

In the allocation table, `shuffled` averages over all assignments of observed lengths within each pool and block. `family` also holds mechanism fixed. `inside` further holds drift status fixed, leaving three objects per cell in U/V and two in W/X. Controlled conditions already specify drift, so the last split is omitted there. Predictions follow the original acquisition paths. A positive gap favors managed allocation. The W/X blind-block gain shrinks from 0.007076 under broad reassignment to about zero under the strictest reassignment.

For the W/X interferometer, ordinary error was 0.505412 with the original policy, 0.026045 with the extended dictionary and 0.025635 with the revised opening. These draws followed inspection of U/V. The same-input JEPA score was 0.444672.

## Temporal alignment

Y/Z tested 1,728 fresh objects after the W/X length failures had been inspected. All 18 systems were then known. Researchers allowed longer experiments. Both readers chose among time references using the new measurements.

`c` denotes CWM and `j` denotes the joint-embedding comparator. A short-only design uses 32 four-action pairs. The alignment design uses 24 four-action pairs plus four eight-action calibration pairs. Both have 128 actions per side. Resets, measurement count and allowed experiment lengths differ.

`24` and `32` give native predictions from short pairs. `prefix` and `suffix` use a fixed four-action window. `adapt` chooses the native, first-window, last-window or zero forecast. `chosen` rows count these selections across the 96 objects of a family. The same choice applies at both test lengths. In a post hoc sensitivity analysis excluding the flow meter from the four recent systems, the CWM reductions were 0.1165 [0.0743, 0.1566] for length six and 0.1292 [0.0902, 0.1666] for length eight. Each reader's gain subtracts adaptive error from its 32-short-pair error. `gain_diff` subtracts JEPA gain from CWM gain. `j_minus_c` compares the two adaptive readers.


## Visual planning and measurement

[vision.csv](vision.csv) contains aggregate results from the final appendix. The columns identify the study, number of independent groups, number of cases, condition, method, metric, unit, estimate and optional paired interval. A blank interval means no interval is supplied for that row. A count is in tasks or cases. Differences in success rates are in percentage points (pp). Preserve the order of subtraction in the metric name. Estimates on the same tasks are paired and repeated observations do not increase the number of independent settings.

The original R1 planner uses geometric calibration. The shared-feature study replaces that input path with a coordinate head on a frozen visual encoder. The two-strike study allows a reset. The diagnostic study introduces controlled physical and sensor changes, and the PushT study uses a separate adapter. The input controls and some matched-budget comparisons were added after inspecting initial results. These are simulator experiments.
