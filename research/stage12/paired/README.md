# Paired surface kernel baseline

This independent NumPy baseline learns a predictor from paired device histories. It uses fixed features and statistical estimation. There is no persistent program language and no learner or simulator import. The scalar source response is observed at the final two input knobs on channels 0 and 1. All other inputs are three-channel histories with eight steps. The adapter receives no family labels, physical formulas, review readings or scoring histories. The external runner owns the review decision.

## Interface

From the stage12 directory, import paired. Use m = paired.fit(demos, xs, ys, xt, yt) where demos contains eight (xs, ys, xt, yt) tuples, one for each earlier device. Each xs and xt is a (48, 8, 3) input array and each label vector has length 48. m.zero(X) needs only the historical pairs and new-device source data. Its surface and historical predictor are fixed before the target arguments are read. m.predict(X) additionally adapts using that device's 48 target observations. Each produces a vector of length len(X).

## Estimation

1. Estimate each source surface by ordinary kriging on the final two knob readings with a Gaussian kernel, unknown constant and observation variance 2 × 0.35². Normalize by the source label variance with floor 0.55². Select from seven fixed widths between 0.19 and 3.2 by analytic leave-one-out error.
2. Embed a target history by evaluating this surface over every ordered pair of the 24 observed scalar coordinates. Other fixed views include current and preceding inputs, averages, differences, products, and temporal statistics. The resulting 2,271 features define rank-one kernels. Fit the historical regression on all eight data pairs. Greedily add the feature with largest absolute residual correlation, reject correlations above 0.994 with selected columns, and keep up to 14 columns. Choose a path prefix using conditional ridge leave-one-out error with a length penalty. The score is conditional on which features were shortlisted. No disjoint validation claim is made.
3. Fit a target residual kernel either around this historical prediction or around zero. Center the raw histories, endpoint features, source response traces, and prior prediction. Compare a linear kernel and the average of linear and degree-two polynomial kernels, with five regularization strengths. Use conditional leave-one-out squared error to select the residual model and offset. Full and historical predictions can differ even on a null task.

## Developer checks

Run `python -B paired/dev.py` with one BLAS thread. These are artificial development fixtures, generated solely for this code. Twelve new toy devices cover average, modulated terminal, and null responses. The script checks that changing the new-device target observations leaves the zero-target model unchanged, batch and single-history predictions agree, and factored surface evaluation matches a direct kernel sum. It tests that both learned predictors improve over a zero forecast on the two signal fixtures.

On the development machine, mean fitting time was about 0.028 seconds. Mean MAE for the average fixture was 1.1472 for a zero forecast, 0.3709 for historical transfer, and 0.3801 after adaptation. For the modulated fixture these were 1.5011, 0.4227 and 0.4486. On the zero fixture they were 0, 0.1166 and 0.1421. These figures do not describe performance on the study. The design and settings were fixed without reading the study mechanisms, evaluation data, other learners or their results.
