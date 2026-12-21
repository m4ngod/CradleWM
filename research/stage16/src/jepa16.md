# Action-conditioned vector JEPA

This is a small task-trained time-series adaptation. It uses no pretrained image or video weights. The comparison concerns the models implemented here under identical observations. It does not estimate the performance of the published vision checkpoints.

## Sources and adaptation

- [Assran et al., I-JEPA, 2023](https://arxiv.org/abs/2301.08243) motivated prediction of a withheld target representation from encoded context, with a momentum target encoder.
- [Assran et al., V-JEPA 2, 2025](https://arxiv.org/abs/2506.09985) motivated conditioning future latent prediction on the action sequence. The present implementation uses a tanh recurrent predictor, has no image tokenizer and learns directly on the measured device trajectories.
- [Bardes et al., VICReg, 2021](https://arxiv.org/abs/2105.04906) motivated a variance floor. We use only the variance term, with our own scale.

## Per-encounter procedure

One update receives the same four independent reset measurements, 12 control paths and 96 measured five-vectors as the other learners. It fits on nine paths and selects checkpoints on the last three. The measurement mean and pooled RMS scale (floor 0.1) come from the first nine. The mean of the four resets supplies the initial context. There are no mechanism labels.

The trainable context encoder sums a fixed isometric linear lift of the five channels and 0.35 times a 5–24–12 SiLU network. A second encoder starts as its copy, receives no gradients and updates by exponential moving average with retention 0.97. The predictor maps the encoded initial context into a 32-dimensional recurrent state. At step t its input contains the current two controls, 16 learned SiLU control features, the previous observation embedding when visible and a visibility bit. It predicts 12 latent coordinates at each step.

Each training trajectory is replicated with visible prefix lengths 0, 0, 2 and 5. Copies with no visible prefix model the evaluation setting. The shared predictor minimizes mean squared error against the target encoder on withheld suffixes. The loss also adds 0.08 times the mean squared disagreement between the partial-prefix and open-loop forecasts on the corresponding suffixes, and 0.1 times the mean shortfall of context feature standard deviations below 0.35. Variance uses a 0.0001 additive stabilizer. The fixed lift and variance penalty discourage collapse. Mean latent and target standard deviations are logged as diagnostics.

The latent learner uses 160 full-batch AdamW steps, weight decay 0.012, learning rate 0.013 reduced to 0.004 after 108 steps and gradient norm limit 1. Checkpoints at 0, 20, 48, 88, 124 and 160 steps compete by observed open-loop MAE across all eight steps of three validation paths. Each candidate gets a centered linear ridge probe (penalty 0.16) from predicted embeddings to readings fitted on the nine fitting paths. After selection the probe alone is refitted on all 12 paths. No measurement regression gradient enters representation learning.

The first encounter starts from random weights. At each later encounter every archived network is evaluated with a new ridge probe fitted to the first nine paths. The network with lowest fitting MSE is copied and adapted. All selected networks remain in that learner's own bank. The optimizer starts fresh, and no external archive or score is available. The implementation cannot use the encounter order as a task label. Prediction runs the selected network from the current measured reset and action sequence alone. No intermediate readouts are fed back, including on longer horizons.

For CPU reproduction set PyTorch, MKL and OpenBLAS to one thread before constructing the first agent. The code uses NumPy and PyTorch. A model instance is local to a single stream.
