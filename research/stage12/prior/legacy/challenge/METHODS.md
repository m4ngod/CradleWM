# Internal holdout of smooth nonlinear responses

The internal task author received a common history interface, a target amplitude and requirements for time dependence and cross-channel nonlinearity. The author could consult the previous task descriptions. The new learner and its results were not consulted. The following simulated sensors illustrate input-output relationships, with no empirical calibration to physical devices.

## Access

Use Python and NumPy. Run `python -B selftest.py` from this directory to check development groups 10000 through 10127. Groups 0 through 31 are reserved for evaluation after the implementation freeze. One call to `worlds.make(g)` returns five objects with fixed names, commands `x`, clean response `y` and noise `noise`. Keep the mechanism names and generator parameters hidden from the learner. The only permitted reading is the sum of response and noise on a paid acquisition or review action. Score against clean responses on the separate test sets. Keep all four changing objects together when resampling a group. Score the stable objects separately.

Each history has eight steps of three real commands. Rows 0 to 191 are selectable with eight ordinary starting commands. Rows 192 to 207 are independent review histories. Rows 208 to 463 are independent ordinary tests. In those three pools, all components are independent uniforms over [−1, 1]. Rows 464 to 511 are transfer tests. Here every axis starts uniformly and then follows a symmetric random walk with uniform increments in [−0.48, 0.48], reflected at the interval boundaries. This preserves uniform one-step marginals while inducing substantial temporal dependence. Signal energy may change. Interpret transfer errors alongside the changed response distribution.

## Mechanisms

A fresh permutation assigns the channels a, b, c for each object. Each changing object has a random polarity and a gain independently uniform from 4.2 to 4.8 times a fixed unit conversion. All other parameter ranges below are uniform. Step lengths are one. Each record has independently seeded streams for commands, response parameters and observation noise. Paired-reading noise is independent Gaussian with standard deviation 0.35 times the square root of two millimetres.

1. **Spot.** A transducer reads the signed first moment of a Gaussian light spot through a limited aperture. Average the responses a exp(−0.5 (a / w)²) over all eight steps with w in [0.29, 0.39]. Small offsets initially increase the signal and large offsets attenuate it.
2. **Mixer.** A bilinear phase drive is measured in one quadrature. Average sin(k a b) over eight steps with k in [2.6, 3.8]. The product is computed before the phase readout.
3. **Slew.** A logarithmic power sensor compares changes of the commanded position with a constant reference speed. At each of the seven transitions take log(1 + (Δa / r)²) minus log(1 + (0.55 / r)²), then average. The scale r lies in [0.35, 0.55]. Time reversal preserves squared increments but a general permutation changes neighboring pairs.
4. **Rotor.** A damped angular displacement h starts at zero and follows h(t) = ρ h(t−1) + a(t) for eight steps. The measured terminal projection is sin(k h(8) sqrt((1−ρ²) / (1−ρ¹⁶))). Retention ρ lies in [0.65, 0.86] and k in [2, 2.65]. The square root normalizes the Euclidean length of the causal filter without reference to observed outcomes.
5. **Stable.** All clean changes are zero. Observations contain ordinary noise.

The four unit conversions are 21.06, 4.54, 2.60 and 1.42. They are rounded inverse RMS estimates from a separate simulation using NumPy random seed 9937045. For each mechanism in order, draw 100 batches of 4096 independent uniform histories, drawing a permutation and shape parameters once per batch after its commands. Estimate the root of the mean of squared raw responses over those batches. No evaluation histories are used to scale any signal.
