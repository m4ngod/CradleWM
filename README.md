# CradleWM 1.0.0

**[CradleWM: Learning Physical Dynamics through Active Experiments and Selective Revision](CradleWM-1.0-Preprint.pdf)**  
Yuhang Yang · Independent Researcher · English preprint · 18 December 2026

A slider stops short. Did the actuator weaken, did the surface change, or did earlier motion change the object itself? CradleWM tests these possibilities by choosing interventions, fitting predictive variables and comparing proposed changes with the predictor already in use.

The [system paper](CradleWM-1.0-Preprint.pdf) connects the earlier equation-search studies, learned state and model revision to three-push adaptation, planar control and robot video. Selected results follow.

| Evaluation | CradleWM system | Comparator |
| --- | --- | --- |
| Twelve shared observations, endpoint MAE | R3c, 1.068 mm | Trajectory JEPA, 3.050 mm |
| Held-out mechanisms with state fixed at release, contrast MAE | 1.0, 3.509 mm | Trajectory JEPA, 4.382 mm |
| Three pushes with a fixed actuator, goal MAE | Signed adapter with C3 probes, 15.621 mm | J1 with its own probes, 20.717 mm |
| FetchSlide, new goals reached | R1, 123/200 | LeWM, 33/200. With physics calibration, 49/200 |
| PushT, cross-trajectory goals reached | 1.0 adapter, 52/75 | LeWM, 22/75. With physics calibration, 36/75 |

The trajectory baselines use task-specific training. The neural predictor led on familiar braking laws. The three-push gain was concentrated in decreases in resistance and missed the prespecified minimum-effect criterion. Planar comparisons use released weights and equal search budgets with different priors. The geometric predictor alone also reached 52/75 on PushT. V-JEPA 2-AC and RoboJEPA each led the 1.0 motion adapter by 26 to 3 top-ranked matches in 64 DROID windows.

The [1.0.0 implementation](https://github.com/m4ngod/CradleWM/tree/ee172b300f69b9e3ceff197d4e9fc3c6f0281c5e) covers the matched-history learner and its update rule. Earlier systems and task-specific adapters are identified separately in the paper. This preprint expands the [earlier draft on model revision](https://github.com/m4ngod/CradleWM/blob/bf7c7a5fc9258d2d26c746b9e8b290834a497802/CradleWM-1.0-Preprint.pdf). It has not been peer reviewed.

## Cite the preprint

```bibtex
@misc{yang2026cradlewm1,
  author = {Yang, Yuhang},
  title = {{CradleWM}: Learning Physical Dynamics through Active Experiments and Selective Revision},
  year = {2026},
  note = {CradleWM 1.0 preprint},
  url = {https://github.com/m4ngod/CradleWM/blob/main/CradleWM-1.0-Preprint.pdf}
}
```

## Model and tests

Reference implementation by Yuhang Yang. The installable module is cradlewm. The stream test uses a small synthetic simulator. The API covers the matched-history experiment. Planar and robot analyses use separate adapters. No JEPA is required for the model.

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
