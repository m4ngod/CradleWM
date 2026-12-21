# VCD-16 — vector-observation adaptation

This is a local PyTorch implementation for Stage 16. A comparison with VCD-16 applies to this specification and these simulated data only. The authors of the original paper neither ran nor endorsed it.

**Primary source.** Anson Lei, Bernhard Schölkopf and Ingmar Posner, [Variational Causal Dynamics: Discovering Modular World Models from Interventions](https://arxiv.org/pdf/2206.11131), 2022. See equations 8–13 and 27–28 and appendix B.2.

## What is retained

* A shared, trainable graph selects the lagged latent variables and action coordinates available to each conditional Gaussian. Each latent coordinate has its own recurrent state and parameters.
* An encounter-specific binary intervention mask chooses between the nominal and local mechanism for each coordinate. Its parents are determined by the same graph in both cases. Masks have independent Bernoulli entries, with straight-through logistic sampling during training. One draw is shared across all steps in a minibatch. Expected graph size and intervention count each have penalty 0.01.
* Training uses reparameterized diagonal Gaussian latents and the analytic Gaussian transition KL. The representation, observation model and mechanisms are learned jointly. During the final adaptation phase shared parameters are held fixed and only local mechanisms and intervention logits are updated.

## Changes for the continuous, low-data experiment

Every encounter includes four noisy reset observations and twelve controlled trajectories with eight observed steps, all from a fixed initial condition. The first encounter defines the nominal regime. Later encounters arrive without a regime identifier. The learner sees the boundary through the update call. All mechanisms start at zero recurrent state. Five channels are centered on the current measured reset mean and scaled by their individual root mean square after centering, with a floor of 0.15. This calibration uses only paid measurements. It provides no observations during prediction.

The paper's mixed-state experiment used 16 latent dimensions, wider networks and long trajectories from multiple training environments. Here we use five latent variables, a residual linear Gaussian encoder with bounded log standard deviation, a linear decoder and independent ten-unit GRUs. Each scalar transition has a masked linear skip and a recurrent Gaussian head. The transition log standard deviation is clipped to [−3.2, 1.2]. The nominal graph logits start at 1.6, with 3.5 on latent self-edges and 2.6 on actions. The nominal intervention mask is zero. Other intervention logits start at zero.

The loss averages the diagonal KL, 50 times expected squared reconstruction error and an auxiliary squared prediction error. The first three quarters of each optimization use posterior samples at the previous step and prediction weight 2. The remaining steps use the model's own predicted means and weight 7 to reduce rollout drift. This hybrid objective differs from the pure variational bound. Reconstruction expectations are analytic for the linear decoder. Training uses all paid transitions with no labels from unseen actions.

The nominal fit runs 128 Adam updates. On subsequent encounters the learner evaluates saved effective mechanism weights on the new paid trajectories using the current shared graph and decoder. The lowest mean absolute error supplies a warm start for local weights. We replay the nominal and current trajectories together for 24 joint updates, followed by 84 local adaptation updates. Archived weights are retained for later warm starts. This sequential protocol replaces advance access to multiple training environments. Adam moments reset at each optimization phase, gradients are clipped elementwise to ±5 and rates drop to 35% after four fifths of a phase. The source file specifies rates for each parameter block.

Prediction uses the median binary masks, recursively propagates latent means clipped to ±8, decodes the terminal mean and reverses the per-encounter calibration. The diagnostic mask describes changes to learned coordinates. It cannot be scored as a physical intervention label. The implementation uses an agent-local CPU generator. Set PyTorch to one CPU thread in the calling process.
