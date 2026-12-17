# CradleWM 1.0.0

**[When Should a World Model Revise Its Predictions? Active Experiments and Model Selection in CradleWM](CradleWM-1.0-Preprint.pdf)**  
Yuhang Yang · Independent Researcher · English preprint · 18 December 2026

CradleWM tests whether a candidate model predicts new evidence better than the predictor already in use. In 512 simulated objects under stable dynamics, the third encounter reduced mean absolute contrast error from 3.640 to 3.497 mm. After a change of law, the new rule trailed the previous one by 0.076 mm. The paper includes the costs of rejected updates, crossed comparisons with a task-specific joint-embedding model, planar pushing and offline video analyses.

The [1.0.0 implementation](https://github.com/m4ngod/CradleWM/tree/ee172b300f69b9e3ceff197d4e9fc3c6f0281c5e) is the code revision used in this preprint. The manuscript has not been peer reviewed.

## Cite the preprint

```bibtex
@misc{yang2026cradlewm1,
  author = {Yang, Yuhang},
  title = {When Should a World Model Revise Its Predictions? Active Experiments and Model Selection in {CradleWM}},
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
