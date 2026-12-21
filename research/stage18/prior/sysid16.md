# Classical system identification with whole-model recall

The implementation in sysid16.py uses NumPy. Each encounter receives four independent reset readings and twelve complete eight-step input/output records. The output is a five-channel terminal prediction given only the new action sequence. The estimator is deterministic. Its seed argument is accepted for interface compatibility. It does not infer the event type from position or receive a list of changes.

## Local identification

There are 44 fixed proposals. All coefficients are fitted from the current encounter.

- Six finite impulse response (FIR) models use eight input lags, with either linear controls or a quadratic lift containing both controls, their squares and their product. The output has one freely fitted intercept per elapsed step to capture a transient from an unknown initial condition. Centering separately at each duration eliminates these intercepts before estimating the common lag coefficients by ridge regression. The three ridge coefficients are 0.035, 0.8 and 4. For horizons beyond eight, the intercept stays at the step-eight estimate and the lag window advances.
- Thirty-two autoregressive models with exogenous inputs (ARX and nonlinear ARX) use orders one through four, with matching input and output lags. Each uses a linear design, a quadratic control lift, that lift plus current state-control products, or the latter plus all quadratic state products. Ridge coefficients are 0.05 and 1.25. Training uses the measured lagged states. Forecasting feeds back only predictions. Missing earlier lags are zero padded and startup indicators handle the first order-minus-one samples.
- Six kernel ARX models use orders one and two. An affine ridge predictor with penalty 0.25 is supplemented by Gaussian kernel regression on its residuals. Widths are 0.55, 1.4 and 3 in standardized coordinates. Kernel regularization is 0.04.

For ARX models, singular vectors of the centered five-channel observations give state coordinates. We retain at least one direction, and otherwise all singular values exceeding 1.65 times the measurement noise standard deviation (0.06) times the square root of the fitting row count. The four reset readings initialize the state by their mean. The known noise level is a supplied prior. For all regressions, covariate standard deviations are floored at 0.18. Finite rollout predictions are clipped per output to the fitting range expanded on each side by the larger of the observed range and 0.5.

## Selection and retention

Validation uses three folds indexed by trajectory number modulo three. A complete trajectory always stays within its fold. Each fit uses the four shared reset readings and eight fitting trajectories. Validation rolls forward from reset, without seeing measured intermediate outputs. Its loss is 0.65 times MAE across all steps and channels plus 0.35 times MAE at the last step. The lowest mean validation loss selects a local specification, refitted on all twelve trajectories. Agent.cold returns this forecast, independent of prior data.

Agent.predict also considers every previous encounter's refitted local predictor as a frozen whole. Each stored predictor is scored on all twelve current trajectories without any parameter update. Its score competes against the local winner's out-of-fold score. The lowest loss wins and ties favor the earliest stored predictor. All prediction calls leave the fitted models unchanged. The private archive appends one local predictor per encounter even if retrieval wins. Storage grows linearly with the number of encounters. This comparison measures reuse through whole-model retrieval and does not implement modular revision.
