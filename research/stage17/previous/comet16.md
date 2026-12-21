# COMET, vector-observation adaptation

Anson Lei, Frederik Nolte, Bernhard Schölkopf and Ingmar Posner, [Compete and Compose: Learning Independent Mechanisms for Modular World Models](https://arxiv.org/pdf/2404.15109), 2024, Sections 3.1–3.3, Eqs. 1–4 and Appendix C.

Independent PyTorch implementation for the continuous experiment. Results describe this adaptation. The paper studies interactions among objects using image-based observations and no controls. Here the observation interface provides five scalar probes of a system, without object labels. Each probe occupies a slot. The model can learn dependencies between probes, which need not correspond to distinct physical objects.

## Procedure

Each call receives four noisy reset vectors and twelve trajectories of eight transitions. Probe centering and scaling use the reset vectors and the first nine trajectories only. Scale has a floor of 0.12. Each slot contains the standardized value, two lags, reset mean and a one-hot channel code. The lag history starts with the reset mean. All ordered slot pairs, including self-pairs, receive both controls, two control lags and a first-step flag.

Five independently parameterized residual networks predict standardized scalar increments for each pair. They use a 20-unit SiLU hidden layer and a linear shortcut. The first encounter uses 40 warm-up steps minimizing average squared error across all mechanism-context pairs. Competition then takes 98 steps per encounter. For each trajectory and recipient slot, the winner has minimum mean squared transition error over eight steps, with teacher forcing on training transitions. Only the winning pair contributes a gradient. The choice of an extended horizon and a shared warm-up loss follows the stabilization strategy in Appendix C. We used a separate synthetic two-input linear process to smoke-test the implementation and choose the training length and competition horizon before the evaluation worlds were available.

For composition, the mechanisms are frozen. Five independent pair scorers with 15 hidden units and linear shortcuts learn a categorical distribution over all 25 pairs. Targets are the winners on the nine training trajectories. The composition loss is cross-entropy, optimized for 64 steps. At prediction time each slot selects the highest-scoring pair at each step, using only forecast history and controls. A guard clips each standardized forecast to [-4, 4] before the next transition. Predictions return to the original sensor units.

## Continual adaptation

The first call has no prior mechanisms. Later calls retain the previous bank of experts for composition-only transfer. A second copy continues competition on the current nine training sequences and three archived sequences sampled with replacement at each step. The archive stores only training sequences. Both banks receive newly fitted composition heads initialized identically. The primary predictor selects the lower mean absolute error over three reserved trajectories under open-loop prediction, with ties going to the prior bank. The refreshed bank persists for future encounters regardless of which predictor was selected. This online refresh and holdout choice are additions for a stream with no separate pretraining set. The optional predict_prior method exposes the composition-only transfer path. The first encounter uses the same model for both outputs.

The Adam implementation starts a new optimizer in each fit. Initial rates are 0.025 for warm-up, 0.014 for competition and 0.03 for the composition networks. The final quarter of steps uses 30% of each rate. No external checkpoint, task label, source identity or evaluation outcome enters training. Predictions are deterministic given the seed, observations and execution environment.
