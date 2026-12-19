# Rotating input relations

This internal holdout varies a latent direction continuously. The designer knew the input geometry and broad task constraints, had access to earlier task descriptions and did not examine the stage 10 models or scores. These synthetic responses illustrate physical principles without calibration to an instrument.

## Access and scoring

Use Python and NumPy. Running `python -B selftest.py` in this directory checks development groups 10000 through 10127. Groups 0 through 31 are reserved for evaluation after freezing the learner. Each call to `worlds.make(g)` returns three changing objects and a stable control in fixed order. Resample whole groups. Report stable performance separately.

Each record contains a name, 512 command histories x, clean response y, noise and the true axis q. Only the evaluator sees names, q, clean targets and noise. Learning uses authorized commands and paid readings y + noise. Every history has eight steps of three channels. Rows 0–191 are available for acquisition, including eight ordinary starting commands. Rows 192–207 are independent review histories. Rows 208–463 are independent ordinary tests. All components in these three sets are independent uniforms on [−1, 1]. Rows 464–511 are stress tests with each independent uniform value v transformed to sign(v) |v|^1.65. This concentrates probability near zero and can change signal scale. Score tests against clean expected signals. Independent Gaussian contrast noise has standard deviation 0.35 times the square root of two millimetres.

## Direction and mechanisms

Each object uses a fresh uniformly random assignment of the three physical axes a, b, c to the raw input channels. The mixed drive u = cos(θ) a + sin(θ) b uses an independent angle uniformly distributed over a full revolution. The returned unit vector q is in raw channel order, so u is the product of x with q. The stable control has the zero vector. A hidden gain includes a random sign. For post hoc axis audits, a sign ambiguity may be handled by taking the absolute cosine between nonzero directions. An axis audit needs a comparable predicted direction and does not establish a unique causal model.

1. **Flux.** A signed coil current c modulates a saturating field driven by u. The average of c u / sqrt(w² + u²) over eight steps is the response before scaling. The width w is uniform from 0.22 to 0.45.
2. **Clutch.** A signed load c at the end of a transition modulates a smooth measure of relative travel. Average c(t) times [sqrt(r² + (u(t) − u(t−1))²) − r] over the seven transitions. The rounding radius r is uniform from 0.12 to 0.37. Reordering the trajectory changes the measured response.
3. **Detuning.** A resonant sensor reads normalized power L(v) = w² / [w² + (v − m)²]. The output is the mean of L(u) minus L(0). The offset m is uniform from 0.35 to 0.49, and the half-width w is independently uniform from 0.26 to 0.39. The third axis does not affect this sensor.
4. **Stable.** The clean response is zero.

For each changing object the magnitude of the gain is uniform from 4.25 to 4.75 times a unit factor of 6.525, 7.015 or 8.392, respectively. The factors are rounded inverse RMS estimates obtained from independent simulation with NumPy seed 35429906. For each law in order, draw 100 batches of 4096 independent uniform histories. Call the raw response function with a fresh permutation, angle and shape parameters once per batch using the same random stream after drawing each command batch. Average the squared responses before taking the square root and inverting. No evaluation response is used for calibration.
