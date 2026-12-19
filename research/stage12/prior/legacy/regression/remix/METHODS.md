# Internal holdout for reuse of short programs

An internal designer had the names and descriptions of four earlier primitives. The task specified two scalar interactions and two changes inside the computation. The designer used the two supplied generator descriptions and no target-model code or results. Formal groups 0–31 are reserved for scoring after the learner is frozen. Run python -B selftest.py in this folder to check development groups numbered at least 10000. The code depends only on NumPy and Python's standard library.

## Four signal constructions

For a uniformly permuted assignment of raw channels a, b, c and eight time steps, define stroke(a,b) as the net displacement of a multiplied by the mean of b. Preload(c,a) stores the mean of c and multiplies it by the terminal a. Work(a,b) is the average squared increment of a times the contemporaneous b, with products taken before averaging from step 2 to 8. Odd loss(c) is the time average of the cube of c.

1. Coupling multiplies stroke(a,b) and preload(c,a). A displacement-sensitive transducer has a signed gain jointly controlled by the final position and the stored drive.
2. Mismatch takes the absolute difference between work(a,b) and odd loss(c). A two-channel imbalance sensor responds to the size of the discrepancy, independent of which branch dominates. This quantity has a nonzero mean. A fitted intercept may explain part of the response.
3. Cubic drive evaluates stroke(a,b cubed) by changing the signal before averaging. A nonlinear pressure channel modulates net travel according to its mean cubic drive.
4. Slip evaluates work(a minus b,c) on the relative command. Accumulation is driven by changes in relative motion of two surfaces, with signed loading c.
5. Stable has zero true output.

These are synthetic input-output analogues in normalized units. They test transfer of composite expressions. Performance alone does not establish identification of an exact symbolic program. No operation is assumed to be absent from a learner's prior vocabulary.

## Evaluation design

Each object has an independent trajectory pool, permutation, gain and measurement errors. The four unit conversions 43.1, 3.82, 9.15 and 2.09 are rounded inverse population RMS estimates from an independent simulation of 100000 uniform trajectories. Each conversion is multiplied by a random sign and a uniform factor between 4.2 and 4.8. No test response determines a gain or normalizer. Ordinary signal RMS is typically 3–6 mm. The first product has heavy tails, so individual sample RMS can fall outside this range.

Rows 0–191 are acquisition histories, with initial eight ordinary measurements. Rows 192–207 are reserved for independent review. Rows 208–463 are ordinary tests with independent uniform components on [-1,1], as in training. Rows 464–511 are shifted tests with the same independent signs and absolute values raised to exponent 0.55. This increases typical amplitudes. Changes in response scale can affect MAE on the shifted split.

Measurements add independent Gaussian noise with SD 0.35 times the square root of two in mm. Test against clean expected contrasts. Never pass family identities, hidden parameters, unobserved responses or evaluation inputs into the learner. Resample complete groups for paired inference. The design is internally sealed and uses a fixed seed to enable verification.
