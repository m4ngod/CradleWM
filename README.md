# CradleWM 1.0.0

**[CradleWM: World Models as Experimenters](CradleWM-1.0-Preprint.pdf)**  
*Learning What to Remember from Matched Histories*  
Yuhang Yang · Independent Researcher · English preprint · 18 December 2026

A slider reaches the same point at the same speed in two trials. On one trial it sped up early. On the other it sped up late. Will it coast equally far?

CradleWM turns this question into an experiment. Inspired by how infants explore surprising events, the model tests what its current state representation discards. It chooses pairs of motion histories that agree at release, learns a recurrent state from the difference in travel and checks that state against its current predictor on fresh trials. A single paired difference both reveals missing information and provides a training target.

## What a measured target changes

A constant score on every path predicts zero difference and fails the update test. The measurement stays fixed even when the learned representation changes. This removes the option of improving agreement by shrinking the target along with the predictor. Individual features may still lose information, and joint-embedding methods can protect against collapse by other means.

The paper proves that adding the same offset to both measurements of a pair preserves the complete sequence of adaptive choices, fits and decisions after the alarm. Among 2,304 simulated objects, even large common offsets changed no selection or decision. An additional 2 mm discrepancy between the sides changed 258 decisions. Independent measurement also matters when support labels are corrupted. In a controlled mismatch test, using fresh trials for review cut harmful adoptions from 936 to 159 relative to reusing fitting trials.

## Experimental results

On 1,536 new simulated objects from four held-out brake families, the [released learner](https://github.com/m4ngod/CradleWM/tree/ee172b300f69b9e3ceff197d4e9fc3c6f0281c5e) reduced mean absolute error in predicted displacement differences by **19.9%** relative to a task-trained trajectory JEPA. CradleWM led in all 12 pools. The paired reduction was 0.873 mm (95% bootstrap interval 0.766 to 0.978 mm). Neither learner adopted extra state on any of 768 visible-state controls.

| Study | System and result | Comparison |
| --- | --- | --- |
| Matched histories, 61,440 test pairs | CradleWM 1.0, 3.517 mm | Trajectory JEPA, 4.390 mm |
| Moving-belt Dahl contact, 15,360 test pairs | CradleWM 1.0, 4.073 mm | Trajectory JEPA, 6.073 mm. The neural method led on the shifted subset |
| Identical endpoint observations on four held-out families | CradleWM 1.0, 3.517 mm | Smooth FIR, 3.907 mm. Gaussian kernel ridge, 3.865 mm. Scalar or FIR selection, 3.525 mm |
| Stable third encounter, 480-object return study | 157 replacements, 3.616 mm | Zero-only review, 364 replacements and 3.842 mm |
| Third encounter, 512-object stream study | CradleWM 1.0, 3.497 mm | Review against zero alone, 3.640 mm |
| Six pushes, equation composition | Earlier prototype, 191/192 term sets recovered and 943/1,536 goals reached | Restricted library, 728 goals. Discrete action ceiling, 944 |
| Twelve shared observations, endpoint error | R3c, 1.068 mm | Trajectory JEPA, 3.050 mm |
| Three pushes with a fixed actuator, goal error | Signed adapter with C3 probes, 15.621 mm | J1 with its own probes, 20.717 mm |
| FetchSlide, new goals reached | R1, 123/200 | LeWM, 33/200. With physics calibration, 49/200 |
| PushT, cross-trajectory goals reached | 1.0 adapter, 52/75 | LeWM, 22/75. With physics calibration, 36/75 |

The learner used no cross-object training. With 32 measured paths per investigation it read 32 scalar responses, compared with 208 for the trajectory ensemble. Median CPU latency favored CradleWM for a fresh bank of possible experiments and the neural system for a reused bank. A separate streaming implementation reproduced predictions on all 44,360 accepted-model test pairs with at most three recurrent coordinates, fixed coefficients and the previous velocity.

Exchanging the selected experiments between the two learners located the main advantage in how CradleWM used the evidence. A strong fixed design remained competitive. The neural predictor led on familiar brakes. In the three-push study the gain concentrated in decreases in resistance and missed the prespecified minimum-effect criterion. The planar studies use released weights and equal search budgets with different priors. Geometry alone also reached 52/75 on PushT.

The [paper](CradleWM-1.0-Preprint.pdf) distinguishes the 1.0 replication from the earlier prototypes and task-specific adapters. It also examines how the model responds when motion order changes, a physical law switches or a demonstration comes from another environment. This is a preprint.

## Cite the preprint

```bibtex
@misc{yang2026cradlewm1,
  author = {Yang, Yuhang},
  title = {{CradleWM}: World Models as Experimenters},
  year = {2026},
  note = {Learning What to Remember from Matched Histories. CradleWM 1.0 preprint},
  url = {https://github.com/m4ngod/CradleWM/blob/main/CradleWM-1.0-Preprint.pdf}
}
```

## Model and tests

Reference implementation by Yuhang Yang. The installable module is cradlewm. The stream test uses a small synthetic simulator. The API covers the matched-history experiment. Planar control studies use separate adapters. No JEPA is required for the model.

## Run from this directory

Use Python 3.10+ and NumPy 1.26+ (NumPy 2.x recommended). No model downloads, package installation, network access, or GPU are required for the core.

    python -m unittest discover -s tests -v
    python demo.py
    python -m stream.run

An optional installation in an existing Python environment is available via pip install . with setuptools. The stream simulation writes its own objects.csv and summary.json. Run in a copy to preserve the included outputs. Floating point libraries can change selections near ties. Keep numerical libraries at one thread for these small solves.

## Contract

The state predictor returns the endpoint contrast in mm at 240 ms after release for two histories. A path is a sequence of 41 scalar velocities in m/s sampled at 50 Hz. The measurement callback receives one path and returns the coast displacement in mm. Paired paths match trapezoidal displacement and the last two velocities. Alternate sign conventions require simultaneous changes to both prediction and target.

CradleWM.update takes eight warm paths, a pool of at least eight paired histories (256 in the study), four new challenge pairs, and a measurement callback. It first checks a local affine fit to visible endpoints. When triggered it selects and measures eight pairs sequentially, fits a compact recurrence, freezes its prediction and the incumbent prediction, then measures all four challenges. Review exposes both predictions, observations, scores, selected indices and the decision. A missing decision means no alarm. Only an accepted candidate replaces the persistent predictor. The caller supplies independent designs on each invocation. Exact duplicates are rejected within an instance. The core cannot detect shared noise, hidden dependence, or prior use by other processes. Do not reuse challenge data for selection. Use separate test paths to measure generalization.

The function decide also accepts external prediction vectors as in the adapter studies. On the matched-history protocol the single-path noise standard deviation is 0.35 mm. For candidate p, incumbent b and observations y, require (i) a trigger, (ii) normalized alignment above 3.5, (iii) a squared-error reduction above 20% relative to zero, and (iv) above 20% relative to b. Both inequalities are strict. A perfect incumbent stays. The zero-gain denominator has a small numerical floor. The legacy confirm helper only reproduces the zero-reference diagnostic. It does not modify a deployed predictor.

## Scope

Each instance covers one object. It keeps the current predictor and a review history in memory. Retain the instance across encounters. No new challenge means no replacement. A change to a different physical law can make retained knowledge stale. Four challenge pairs offer no general guarantee. Other time scales, sensors and units require new calibration. This is an experimental model, with no hardware control interface or safety certification.

The stream regression study includes a simulated brake and an aggregate reference output. Its four encounters compare retaining a learned predictor, replacing it after a zero-only test, and freezing after the first encounter. The third-encounter mean absolute contrast errors were 3.497, 3.640 and 3.755 mm respectively. After an abrupt change of law the values were 4.372, 4.296 and 7.202 mm. These are synthetic, conditional results. See [test plan](stream/PLAN.md) and [reference summary](stream/summary.json).

## Earlier preprints

* [Testing physical predictions with matched observations, R4](CradleWM-R4-Preprint.pdf)
* [CradleWM, v0.6](CradleWM-v06-Preprint.pdf)

The earlier studies describe earlier models. Their results are retained for historical context. This repository publishes the 1.0 core, tests and English preprints. Raw records and model checkpoints remain private.
