# CradleWM

**[Beyond JEPA. CradleWM and a New Generation of World Models](CradleWM-1.0-Preprint.pdf)**  
Yuhang Yang · Independent Researcher · Expanded English preprint · 19 December 2026  
[Previous paper](https://github.com/m4ngod/CradleWM/blob/00813e32b0dc2e1689bd3b68cf3802c9a0d83f58/CradleWM-1.0-Preprint.pdf) · [Results and definitions](results/README.md) · [Earlier experiments](docs/earlier.md) · [Changelog](CHANGELOG.md)

A slider reaches the same place at the same speed after two different journeys. Will it coast equally far? CradleWM chooses journeys whose endpoints match, measures what changes and tests whether its current prediction should be revised. When several explanations fit, it can repeat a measurement, vary the earlier history or change how recent actions are combined.

This research update keeps the original 1.0.0 interface and adds four experimental modules. Each protocol has its own observations and budget. The fitted models run independently of JEPA. The comparisons below concern task-trained joint-embedding predictors in simulation. The expanded paper also tests visual planning under shared input and measurement budgets.

## Results at a glance

### Which image should a planner reread?

On 200 simulated FetchSlide tasks, the historical R1 adapter reached 97 goals by revisiting frames with poor detections, 86 by starting with the goal, and 77 in random order. Each policy requested the same number of images on each task, 869 in total. The detection rule was designed by hand. In a separate shared-encoder comparison with a demonstration, R1 reached 69 goals and LeWM with PhysiCal reached 49. The paired 95% interval for the difference included zero and the neural planner had lower mean distance. See [aggregate results](results/vision.csv) and the final appendix for the controls.

The expanded paper restores the original architecture, representation and review tests, responses to changes of law and demonstrations, equation search, transfer and planning attribution. It reports each version separately.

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
  note = {Research preprint, 19 December 2026},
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

* [Beyond JEPA, shorter edition, 19 December 2026](https://github.com/m4ngod/CradleWM/blob/c5aa7c07cd41b439395dcc2f608761270affbf21/CradleWM-1.0-Preprint.pdf)
* [World Models as Experimenters, 18 December 2026](https://github.com/m4ngod/CradleWM/blob/00813e32b0dc2e1689bd3b68cf3802c9a0d83f58/CradleWM-1.0-Preprint.pdf)
* [Testing physical predictions with matched observations, R4](CradleWM-R4-Preprint.pdf)
* [CradleWM, v0.6](CradleWM-v06-Preprint.pdf)

The earlier studies describe earlier models. Their results are retained for historical context. This repository publishes the 1.0 core, research modules, tests, aggregate results and English preprints. Raw records and model checkpoints remain private.
