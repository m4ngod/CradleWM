# CradleWM

**Beyond JEPA. CradleWM and a New Generation of World Models**  
Yuhang Yang · Independent Researcher · 22 December 2026

**[Read the Stage 30 preprint](CradleWM-1.0-Preprint.pdf)** · [LaTeX](paper/stage30/source/article.tex) · [Download source](paper/stage30/CradleWM-Stage30-LaTeX.zip) · [Experiment code](research/stage30/) · [Table S1](research/stage30/Table-S1.pdf) · [Download the supplement](paper/stage30/review/CradleWM-Stage30-Anonymous-Supplement.zip)

CradleWM is a biologically inspired world model that learns through **active falsification**. A child can drop an object to test an expectation about gravity and learn from the way it bounces. CradleWM uses a prediction to choose an experiment, then uses the result to revise the equation that carries the past into the future.

## What does a model learn from its own experiment?

Try the same command twice, once from rest and once after four other commands. In a simulated duct, a pressure sensor read −0.672 and −0.068. A model that sees only the current command must give the same answer both times. CradleWM seeks out such differences and uses them to learn how much of the previous state to retain. A second instrument receives the learned computation and fits its own sensor readout.

In Stage 30 we varied which two challenge pairs the learner chose and whether it could revise its rules. The six conditions share 22 initial paths, four validation paths and three new paths at the receiving instrument. Each has 30 source paths in total. We changed the sensor basis while keeping the underlying process fixed.

| How the challenge was chosen | Frozen rules | Editable rules | Drop in recipient MAE |
| --- | ---: | ---: | ---: |
| Random pair | 0.22496 | 0.21818 | 0.00678 |
| Maximum ensemble disagreement | 0.22496 | 0.21746 | 0.00750 |
| **Active falsification** | 0.22496 | **0.20988** | **0.01508** |

Across 432 dynamic trials on six simulated devices, all three selectors produced identical recipient predictions with frozen rules. With revision enabled, active falsification reduced recipient error by **3.81%** relative to random exploration and **3.49%** relative to ensemble disagreement. The recipient could decline any offer. The averages include all such decisions.

[Learning rule](research/stage30/revision.py) · [Prespecified comparisons](research/stage30/expected/main/primary.csv) · [Results by device](research/stage30/expected/main/per_design.csv) · [Rule histories](research/stage30/expected/main/lineage.csv) · [All 18 conditions](research/stage30/Table-S1.pdf)

### Reproduce Stage 30

From a fresh checkout, use Python and NumPy on CPU. The first command checks the public release. The second regenerates both study grids and compares the results with the published tables.

~~~sh
python -B research/verify_stage30.py
python -B research/stage30/reproduce.py 6
~~~

The [reproduction guide](research/stage30/README.md) explains the output and the choice of worker count. The study writes its data to a local, ignored `runs/` directory and preserves existing runs. [Paper editions](paper/README.md) · [Research guide](research/studies.md) · [Changelog](CHANGELOG.md)

## Earlier papers and experiments

The Stage 25 [short paper](paper/short/CradleWM-Short.pdf) and [long paper](paper/long/CradleWM-Long.pdf) remain available with their [short](paper/short/CradleWM-Short-LaTeX.zip) and [long](paper/long/CradleWM-Long-LaTeX.zip) LaTeX bundles.

Consider a simulated magnetic actuator. Two histories end with the same three commands. The initial model predicts equal final readings. The model's new rule predicts a gap of 1.828. The instrument reports 1.702. The [runnable example](research/stage24/replay24.py) shows how a single number carried through the history changes that prediction.

## When should the learner reuse a rule?

A grain dispenser can give identical readings when the outlet is shut, whether the hopper is empty or full. In [Stage 25](research/stage25/README.md), a bounded state competes with the original recurrent graph. The search chooses what adds to the state, what depletes it and which features the next instrument needs. Two cohorts each start from scratch on 576 simulated acquisitions across 48 settings.

| Question | Result | Evidence |
| --- | --- | --- |
| Can the learner recover a hidden level? | In the first cohort, 94 of 96 dispenser proposals and 95 of 96 harvester proposals reached R² ≥ .80 both overall and within time. | [Search](research/stage25/learner.py) · [First cohort](research/stage25/summary.json) |
| Does the correction travel? | In the fresh cohort, 478 of 576 acquisitions completed the learning loop. Across six families, eight-step error on new sensors fell from .15772 to .11204. Dispensers and harvesters supplied 99.70% of the net gain. | [Replication design](research/stage25/REPLICATION.md) · [Results](research/stage25/replication.json) |
| Can the learner select better rules at the same adoption rate? | Each group mixed six changes of sensors with six changes of mechanism. Selecting six rules by a representative probe on the recipient cut harmful adoptions from 40.97% under blind selection to 4.34%. Calibration alone gave 5.56%, random probes 5.21% and history contrast 3.69%. | [Probes](research/stage25/probe.py) · [Allocation and selection](research/stage25/diagnosis.json) |

In the four resource families, representative probes beat random probes at a fixed quota on new sensors in both cohorts. The six-family advantage over random was smaller and its corrected interval included zero in the replication. The [directional experiment](research/stage25/DIRECTION.md) separately tests an explicit attempt to overturn the current leader.

## Original three-family benchmark

The Stage 24 study covers 24 simulated settings across three device families. Each setting has three independent acquisitions. The Stage 25 short edition also reports a follow-up replay of the choice of experiment, with the fitted models held fixed.

| Test | Result | Evidence |
| --- | --- | --- |
| Does the learned state track a physical variable? | Across 24 magnetic acquisitions, mean held-out R² was 0.947. Exchanging states between histories raised terminal error from 0.06715 to 0.26230. | [Family means](research/stage24/results/summary.csv) · [Intervention code](research/stage24/diagnose24.py) |
| Does the correction help on new sensors? | Giving the destination the corrected rule reduced eight-step mean absolute error by 25.83% relative to the old record. | [Planned contrasts](research/stage24/results/primary.csv) |
| How much does choosing the experiment contribute? | A post hoc replay of 128 fresh action pools per fit reduced subsequent error by 5.74% versus random choice and 5.56% versus coverage under the same write criterion. | [Design](paper/short/figures/REPLAY.md) · [Policy means](research/stage24/results/conditional.csv) |
| How does prediction compare on identical observations? | Averaged equally over the source, sensor change and dynamics change, eight-step error fell by 45.03% versus vector JEPA, 55.05% versus vector COMET and 18.08% versus classical system identification. | [Controls](research/stage24/BASELINES.md) · [Mean errors](research/stage24/results/summary.csv) |

### Run the example

From the repository root with Python and NumPy, run the following commands on CPU.

~~~sh
python -B research/stage25/verify_summary.py
python -B research/stage25/check.py --smoke
python -B research/stage24/replay24.py --example
python -B research/stage24/aggregates24.py
python -B research/verify_studies.py --replay
~~~

The first two commands verify the 87 Stage 25 comparisons and regenerate one acquisition. The last command verifies the public files and study checks, rebuilds 72 Stage 24 fits and recomputes 9,216 conditional choices. This update includes code, study designs and aggregate results. Individual scores and fitted records stay out of the release. The [research guide](research/studies.md) links each study to its own simulator, comparison and results. The [original preprint URL](CradleWM-1.0-Preprint.pdf) serves the current Stage 30 preprint. The original 1.0.0 package and its API remain available below.

## Earlier studies through Stage 13

A slider reaches the same place at the same speed after two different journeys. Will it coast equally far? CradleWM chooses journeys whose endpoints match, measures what changes and tests whether its current prediction should be revised. When several explanations fit, it can repeat a measurement, vary the earlier history or change how recent actions are combined.

### What did the model learn to change?

The [20 December preprint](https://github.com/m4ngod/CradleWM/blob/4c18f31b5968c0f7f31e56a93c7a123e77e8c789/CradleWM-1.0-Preprint.pdf) follows the experiments from paired measurements to learned memory updates. Section 5 covers the three new studies. Appendix Y shows how two pots can give identical readings until the last action. [Replay the fitted programs](research/trace.py) or download and open the [interactive pottery example in Chinese](research/stage13/CradleWM-Stage13-Lab.html) locally.

| Test | What changed | Where to look |
| --- | --- | --- |
| Equal-size location search | In a retrospective comparison of 63 sites per method, program-derived sites reduced expected target MAE from 2.219 to 1.419 mm. Source MAE rose from 0.269 to 0.386 mm. | [Estimates](paper/matched/means.csv) · [Paired gains](paper/matched/gains.csv) |
| Stage 11 · Graph search | The HOUDINI adaptation won the initial source comparison, 0.756 vs 0.816 mm. A later search won on fresh targets from disclosed families. Only 4 of 128 targets accepted an induced rule. | [First test](research/stage11/results/primary.csv) · [Follow-up](research/stage11/results/b_tests.csv) |
| Stage 12 · Reusable components | Against a kernel with the same demonstrations, CWM lost trial D (0.730 vs 0.627 mm) and won trial F (0.487 vs 0.582 mm). No F case required the latest sorting operation. | [D](research/stage12/results/D/primary.csv) · [F](research/stage12/results/F/primary.csv) · [Additional comparisons](research/stage12/results/F/extra.csv) |
| Stage 13 · Hidden state | Adaptive probes solved 16/16 pottery variants exactly. Ten fixed probes solved 0/16 under the same ceiling, using fewer readings. On springs, removing memory that left the current prediction intact raised next-step error from 0.032 to 0.267 mm. | [Instruments](research/stage13/results/stress.csv) · [Springs](research/stage13/physical/crossings.csv) · [Retention](research/stage13/results/value.csv) |

Run `python -B research/trace.py` from the repository root for a short example. Run `python -B research/verify.py` for the 22 offline checks and `python -B paper/scripts/check.py` for historical table and file checks. See [the research guide](research/README.md) for requirements and study-specific reruns.

The original 1.0.0 interface and four earlier research modules remain available below. Each study has its own observations, prior experience and budget. New simulators and fitted programs are in separate research directories. The original package runs independently of JEPA.

## Earlier results with the original package

### Which image should a planner reread?

On 200 simulated FetchSlide tasks, the historical R1 adapter reached 97 goals by revisiting frames with poor detections, 86 by starting with the goal, and 77 in random order. Each policy requested the same number of images on each task, 869 in total. The detection rule was designed by hand. In a separate shared-encoder comparison with a demonstration, R1 reached 69 goals and LeWM with PhysiCal reached 49. The paired 95% interval for the difference included zero and the neural planner had lower mean distance. See [aggregate results](results/vision.csv) and Appendix V for the controls.

The 20 December edition restores the original architecture, representation and review tests, responses to changes of law and demonstrations, equation search, transfer and planning attribution. It reports each version separately.

### Which memories improve predictions?

Mean absolute error in millimetres on fresh objects. Lower is better. Each domain contains 12 design pools. The matched JEPA uses the same scalar readings, histories, inference procedure and review as the bounded reader.

| Simulated domain | Objects | Previous continuous CWM | Bounded CWM | Trajectory JEPA | Matched JEPA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar mechanisms | 1,536 | 1.076 | **0.613** | 0.852 | 0.824 |
| Four latched brakes | 1,536 | **2.359** | 2.379 | 4.354 | 4.145 |
| Evolving contact | 384 | 2.694 | **0.576** | 5.732 | 2.489 |
| Additional two-law challenge | 768 | **7.220** | 7.233 | 8.483 | 8.143 |

The new candidates include clipped integrators, input-dependent damping and oscillatory features. Researchers designed them after inspecting earlier failures. The bounded reader beats both neural comparators in all 12 pools of each primary domain. It loses to its predecessor in every pool of the latched domain. Of 1,536 controls, 92 triggered the initial screen and none passed review. See [all ablations and intervals](results/brakes.csv).

### Can the learner decide when to measure again?

- **Diagnosis.** On 1,152 controlled U/V objects the fraction with all three decisions correct increased from 95.40% to 98.00% after targeted follow-ups. The advantage over a full-budget projection test at 97.66% is inconclusive. The revised opening on W/X sacrifices some diagnostic accuracy.
- **Allocation.** On the first four unfamiliar U/V systems the controller scored 0.1928 versus 0.1888 for JEPA on identical inputs. On the second four W/X systems the revised controller scored 0.3363 versus 0.4214. Scores are normalized by a zero-contrast forecast within each family. Randomly reassigning the same number of observations across the latter systems increases error to 0.3434. Keeping both family and drift fixed largely removes this difference.
- **Long histories.** Four-action experiments can leave the relevant time window unidentified. Researchers allowed longer trials on new Y/Z objects. Given 128 actions per side, CWM's eight-action error on the second four systems fell from 1.1832 to 0.7382. JEPA also benefited, from 1.1590 to 0.7640. Other families show smaller improvements or regressions.

See [controller scores](results/learning.csv), [budget reassignments](results/allocation.csv), [individual mechanisms](results/mechanisms.csv) and [time calibration](results/alignment.csv). The internal studies are conditional on the selected tasks and training runs. Public tests exercise the learners and synthetic examples. They cannot reconstruct the complete empirical study without the private records and checkpoints.

## Run from this directory

Use Python 3.10+ and NumPy 1.26+. No GPU, network connection or model download is required to run the following commands with NumPy installed.

```sh
python -m unittest discover -s tests -v
python demo.py
python -m examples.continuous
python -m examples.learning
```

The optional command `python -m stream.run` regenerates the historical streaming experiment and writes local results in `stream/`. To install the core and the research subpackages, run `python -m pip install .` in a suitable environment. Pin a commit when citing an experimental module. The package version still identifies the 1.0.0 core.

| Module | Entry points | Protocol |
| --- | --- | --- |
| [cradlewm](cradlewm/) | `CradleWM`, `decide` | Persistent incumbent and independent review |
| [revision](cradlewm/revision/) | `experiment`, `revisit` | Second encounter and a challenge to a learned rule |
| [guarded](cradlewm/guarded/) | `experiment`, `acquire` | Transition growth and tests of paired levels |
| [continuous](cradlewm/continuous/) | `learn`, `predict` | Continuous motion and bounded memory, up to 32 paths |
| [learning](cradlewm/learning/) | `diagnose`, `learn_diagnostic`, `learn`, `learn_revised`, `learn_clock` | Fixed and revised tests, 24–32 pairs or a separate length calibration |

[Continuous example](examples/continuous.py) uses a single-path measurement callback. [Learning example](examples/learning.py) returns two finite readings for each pair. Each path requires a reset of the same object. Measurement scale and noise matter. The command controller assumes a side noise standard deviation of 0.35. The decision to stop uses a heuristic price, and a diagnostic flag alone does not authorize a change in a physical controller.

## Cite the preprint

```bibtex
@misc{yang2026cradlewm,
  author = {Yang, Yuhang},
  title = {Beyond {JEPA}. {CradleWM} and a New Generation of World Models},
  year = {2026},
  note = {Research preprint through Stage 30, 22 December 2026},
  url = {https://github.com/m4ngod/CradleWM/blob/main/CradleWM-1.0-Preprint.pdf}
}
```

## Original 1.0 contract

The state predictor returns the endpoint contrast in mm at 240 ms after release for two histories. A path is a sequence of 41 scalar velocities in m/s sampled at 50 Hz. The measurement callback receives one path and returns the coast displacement in mm. Paired paths match trapezoidal displacement and the last two velocities. Alternate sign conventions require simultaneous changes to both prediction and target.

CradleWM.update takes eight warm paths, a pool of at least eight paired histories (256 in the study), four new challenge pairs, and a measurement callback. It first checks a local affine fit to visible endpoints. When triggered it selects and measures eight pairs sequentially, fits a compact recurrence, freezes its prediction and the incumbent prediction, then measures all four challenges. Review exposes both predictions, observations, scores, selected indices and the decision. A missing decision means no alarm. Only an accepted candidate replaces the persistent predictor. The caller supplies independent designs on each invocation. Exact duplicates are rejected within an instance. The core cannot detect shared noise, hidden dependence, or prior use by other processes. Do not reuse challenge data for selection. Use separate test paths to measure generalization.

The function decide also accepts external prediction vectors as in the adapter studies. On the matched-history protocol the single-path noise standard deviation is 0.35 mm. For candidate p, incumbent b and observations y, require (i) a trigger, (ii) normalized alignment above 3.5, (iii) a squared-error reduction above 20% relative to zero, and (iv) above 20% relative to b. Both inequalities are strict. A perfect incumbent stays. The zero-gain denominator has a small numerical floor. The legacy confirm helper only reproduces the zero-reference diagnostic. It does not modify a deployed predictor.

## Scope of the original persistent learner

Each instance covers one object. It keeps the current predictor and a review history in memory. Retain the instance across encounters. No new challenge means no replacement. A change to a different physical law can make retained knowledge stale. Four challenge pairs offer no general guarantee. Other time scales, sensors and units require new calibration. This is an experimental model, with no hardware control interface or safety certification.

The stream regression study includes a simulated brake and an aggregate reference output. Its four encounters compare retaining a learned predictor, replacing it after a zero-only test, and freezing after the first encounter. The third-encounter mean absolute contrast errors were 3.497, 3.640 and 3.755 mm respectively. After an abrupt change of law the values were 4.372, 4.296 and 7.202 mm. These are synthetic, conditional results. See [test plan](stream/PLAN.md) and [reference summary](stream/summary.json).

## Earlier preprints

* [Stage 25 short edition](paper/short/CradleWM-Short.pdf) and [long edition](paper/long/CradleWM-Long.pdf), 21 December 2026
* [Beyond JEPA through Stage 13, 20 December 2026](https://github.com/m4ngod/CradleWM/blob/4c18f31b5968c0f7f31e56a93c7a123e77e8c789/CradleWM-1.0-Preprint.pdf)
* [Beyond JEPA, expanded edition, 19 December 2026](https://github.com/m4ngod/CradleWM/blob/8d118d82093ce154ff64cdca604f5aa0f41926c7/CradleWM-1.0-Preprint.pdf)
* [Beyond JEPA, shorter edition, 19 December 2026](https://github.com/m4ngod/CradleWM/blob/c5aa7c07cd41b439395dcc2f608761270affbf21/CradleWM-1.0-Preprint.pdf)
* [World Models as Experimenters, 18 December 2026](https://github.com/m4ngod/CradleWM/blob/00813e32b0dc2e1689bd3b68cf3802c9a0d83f58/CradleWM-1.0-Preprint.pdf)
* [Testing physical predictions with matched observations, R4](CradleWM-R4-Preprint.pdf)
* [CradleWM, v0.6](CradleWM-v06-Preprint.pdf)

The earlier studies describe earlier models. Their results are retained for historical context. This repository publishes the 1.0 core, research modules, tests, aggregate results and English preprints. Raw measurement logs and historical neural checkpoints remain private. The later studies include fitted numeric components and executable programs.
