# Fixed GRU comparator

From the kit root, call `neural.fit(words, y, seed)` and then `model.predict(words)`.
Each word is a sequence of integers in 0..4, including the possibility of an empty sequence. Labels are real-valued terminal observations. Predictions are real-valued and are never snapped to a discrete output. Every word begins at the same learned initial state. For repeatability use one BLAS thread per worker before importing NumPy.

The model is a single fixed GRU layer with 20 hidden units and an affine scalar output. The command-indexed input matrix is equivalent to a one-hot input projection with its bias absorbed into the five rows. With the three blocks denoted r, g, and c, the transitions are

    h_initial = tanh(start)
    r = sigmoid(h U_r + X_r[action])
    g = sigmoid(h U_g + X_g[action])
    c = tanh(r * (h U_c) + X_c[action])
    h_next = h + g * (c - h)

All trainable quantities are estimated from the supplied measurements. The model does not see simulator states, transition tables, family labels, or intermediate readings absent from the measurements. There are 1,541 parameters. The reset-after GRU uses orthogonal recurrent initialization, diverse initial update speeds, and full backpropagation through the sorted variable-length batches. Initial gate settings are not selected by task or test errors.

Training groups repeated words and averages their observations. Each group gets weight equal to the square root of its multiplicity. With at least twelve distinct words, a uniformly shuffled one-seventh (rounded down) is reserved for validation. Otherwise training error provides the stopping signal. Labels are centered and scaled using training group means only. The optimizer minimizes weighted mean squared error with Adam (0.9 and 0.995), gradient norm clipping to one, and linear learning-rate decay from 0.022 toward 0.0044. The best validation MAE checkpoint is selected at step 1, every 5 steps and at the cap. Stop after 75 steps without improvement and at least 100 steps. The cap is 1,750,000 divided by the number of training command positions, rounded down and clamped to 115..360 steps. Finally the affine head is refitted to all supplied observations by ridge regression toward the chosen head, with penalty 0.3. The recurrence stays fixed during this refit. Model.validation is the checkpoint validation MAE before refitting.

Use `python -B -m neural.test` for the synthetic test, which checks all parameter derivatives of a small GRU by centered finite differences and tests variable lengths, duplicate words, empty words, command validation, and generalization on a toy latch. This is an independently trained, fixed-size neural comparator with the same measurements. Neither capacity nor training compute is matched to adaptive symbolic models. Performance concerns this configuration only.

