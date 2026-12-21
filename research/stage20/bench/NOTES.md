# Independent single-device baseline

`independent.fit(u,y,r)` takes the present device's two-channel commands,
five-channel trajectories, and four five-channel reset readings. No earlier
device, simulated equation, or target label enters fitting. The returned
`rollout(actions)` starts at reset and produces five predictions per step.

Fifteen ridge candidates include one- to three-lag autoregressions with
exogenous inputs (ARX) and a six-tap finite impulse response model. Input
features range from linear through polynomial to saturating projections.
Two candidates include reset transients. The autoregression uses observed
lags during fitting and its own predicted lags during validation and testing.
The offset is the mean reset reading. Companion poles are contracted to a
maximum modulus of 0.987 by scaling each lag matrix with the corresponding
power of the contraction. A per-output bound is fitted on each training fold.

Three deterministic folds withhold complete trajectories by index modulo
three. Each validation score combines full-trajectory MAE (55%) and MAE
over the last three steps (45%). The best five candidates are refitted on
all current observations and averaged with exponential weights based on the
validation scores. The temperature is the greater of 0.007 and 11.5% of the
lowest validation score. All choices use the same rule at all budgets.

The baseline is a paired, observation-matched predictor. It does not choose
the actions and its computational cost is unconstrained relative to CWM.
Development smoke tests used Stage 19 systems only.
