# HOUDINI (enumerative adaptation for short scalar histories)

Independent NumPy implementation for the CradleWM stage 11 comparison. Label results **HOUDINI adaptation**. The experiments measure this specified implementation on a new task. They do not replicate the original experiments or estimate the performance of every HOUDINI search space.

## Method and source checks

Valkov, Chaudhari, Srivastava, Sutton and Chaudhuri, [HOUDINI, Lifelong Learning as Program Synthesis](https://proceedings.neurips.cc/paper_files/paper/2018/file/edc27f139c3b4e4bb29d1cdbc45663f9-Paper.pdf), NeurIPS 2018, Fig. 1 and sections 2–3. The paper offers enumerative and evolutionary synthesis. This implementation follows the enumerative strategy.

The [author repository](https://github.com/trishullab/houdini/tree/08da82ba4e7cad26012ee9082c727c8f475d1126) was consulted at commit 08da82ba4e7cad26012ee9082c727c8f475d1126. In particular, HOUDINI/FnLibraryFunctions.py defines zero-padded list convolution, HOUDINI/Synthesizer/SymbolicSynthesizer.py implements symbolic search, and HOUDINI/Interpreter/Interpreter.py uses Adam, a regression MSE option and validation-based model selection. This directory contains original code and has no dependency on the historical PyTorch environment.

## Fixed adaptation choices

* The required input type is List8[Real3], and the output is Real1. Generating incoming arrows from the output backwards unifies exact instantiated types. Paths are ordered by length. One fresh or frozen neural call appears in each base term, with at most three arrows. This is a finite monomorphic specialization of the list language. There are 27 legal syntax trees before optional transfer. Some compute equivalent functions. The grammar does not include graphs, polymorphic unification over new dimensions, arbitrary recursion or evolutionary mutation.
* Available arrows are composition, pointwise map, a zero-padded width-three convolution (window followed by map), a fixed first difference, flattening, and folds over scalars or vectors. Fold coefficients implement sum, first, last, endpoint change or exponential decay with a factor of 0.65. The weights have unit L2 norm. The first difference uses a zero predecessor and divides by sqrt(2). Fixed linear reductions can be compiled into matrix products. The direct 24-input MLP can distinguish temporal positions even without a fold. No LSTM or learned recurrent cell is included.
* New atoms are width-eight tanh networks with an affine skip and input dimensions 3, 9 or 24. Trainable weights include biases. Deterministic initialization uses seed 111074 plus dimension. Full-batch Adam minimizes half MSE plus 0.0005 times the squared weight norm with step 0.045, moments 0.9 and 0.999, epsilon 1e-8. Training targets are centered and scaled with a 0.45 mm standard deviation floor in each training fold.
* Each candidate competes at 12, 32 and 64 epochs using three shuffled cross-validation folds inside the fitting budget (seed 1511). At 48 contrasts each split has 32 for training and 16 for validation. Only pooled out-of-fold squared error selects the term and epoch. Ties use program order, branch name, epoch and permutation index. Refit on all fitting examples for the chosen number of epochs. The external 16 review contrasts, evaluation labels, mechanism class and simulator are unavailable to fit().
* Transfer sequences have length two. Every fresh target candidate remains available. The source winner adds its neural module with all internal weights fixed, applicable at each compatible typed position. Target options include a scalar affine fit after the fold (ridge 0.01 on gain and no intercept penalty) for each of six channel permutations, or a fresh 1-to-1 MLP after the frozen call before reduction with the original channel order. There are 20 compatible positions for input width 3, five for 9 and two for 24. The number of candidate structures with transfer is thus 27 plus seven times the compatible count. Target training cannot modify the source. The scalar calibration outside the neural module is task-specific. A transfer chain longer than two would require managing the union of preceding libraries separately.
* All methods receive observations from the outer experiment. The baseline has no intrinsic query policy, physical archive, explicit fault diagnosis, extra pretraining, or simulator access. Any acquisition, incumbent or review common to the methods belongs to the harness. Equal measurement budgets do not imply equal candidate counts, prior knowledge or compute.

## API

From the stage11 directory use Python with NumPy and one BLAS thread per process.

```python
import houdini
source = houdini.fit(source_x, source_y)
target = houdini.fit(x, y, library=source)
forecast = target.predict(test_x)
record = target.export()
copy = houdini.restore(record)
```

The field expression gives the base program in outer-to-inner order. A true reused flag marks a frozen call. perm indexes the lexicographically ordered permutations of (0,1,2). An adapter array stores a trained scalar neural head applied to each result of the frozen call. The record also contains all parameters required for prediction without the source model.

## Development-only checks

Run `python -B houdini/verify.py`. At development time this script used only locally constructed examples. It checks every weight derivative for widths 1, 3, 9 and 24 by finite differences, every term's type, all 162 term/permutation pairs and 324 JSON round trips. The maximum observed gradient discrepancy was 1.4e-10.

The synthetic sanity task uses eight draws (seed 2024), 48 independent uniform histories with Gaussian noise of standard deviation 0.35 times sqrt(2) mm and 256 independent clean evaluation histories per draw. The source averages six times tanh of twice channel 0. The target reads negative three times tanh of twice the last value of channel 1. MAE averaged 0.242 mm on sources, 0.349 mm on targets with transfer available and 0.382 mm on targets trained from scratch. Six targets selected a frozen source atom. This is a development check of the wiring and reuse capabilities. These objects and scores are excluded from the stage 11 evaluation.

