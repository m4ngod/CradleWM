# CradleWM 12 · Research kit

Internal simulation, 20 December 2026. The English preprint and prior code are independent of this snapshot. This kit contains the vocabulary, higher-order programs, source code, descriptive record, scoring tables and runnable tests. Private trial logs are excluded. No network or model downloads are required. The operator catalogs are fitted state, not original histories. The public copy preserves all experimental locks. Its distribution manifest covers this README and the released files.

## What the interface can do

1. Calibrate a physical component. Provide eight-step three-channel histories and a scalar reading of the current component at the terminal values of channels 0 and 1. Fit with 48 contrasts, then review on 16 disjoint additional histories. A reviewed symbol is a numerical table stored by content. A declined extension retains a stage 11 symbolic representation at the same interface.
2. To learn how an apparatus uses components, pass eight pairs. Each consists of a calibrated operator and 48 histories and readings under the changed apparatus. The program accepts another operator in the same role. Its structure and numerical weights are learned from the eight pairs.
3. On an unseen component, supply its operator without any apparatus measurements for an initial prediction. With 48 apparatus fitting readings adapt only the final gain and bias; 16 independent measurements decide whether this forecast may replace the running one. Selections that lose review are scored with the common reference.
4. An independent supplement can remove the routing hints. It uses eight noisy target probes on known components with new histories, without per-case adjustment. This tests active identification of compositions. It does not test discovering a component that was never calibrated.

The study is about executable numerical operations in a growing vocabulary and their use in new computations. The grammar, candidate generator, measurement interface, role of the ports and coupling between source and alternate readouts are given. There is no claim of unrestricted invention of machine instructions. Read PLAN.md for formal conditions. The supplementary plan is RECALL.md.

## Calling the initial controller (A)

```python
from cradle12 import Language, bind_source, learn_rewrite, prepare

vocabulary = Language()
# For each source, first freeze a proposal, then provide review labels once.
finish = bind_source(vocabulary, source_x, source_y, source_review_x)
symbol, evidence = finish(source_review_y)
# Three-tuples in historical_pairs are (symbol_i, changed_histories_i, changed_y_i).
program = learn_rewrite(historical_pairs)
zero_shot = program.run(symbol, test_histories)
# The incumbent must already be frozen. Do not give it the review labels.
decide = prepare(program, symbol, new_x, new_y, new_review_x, incumbent)
forecast, choice = decide(new_review_y)
prediction = forecast(test_histories)
```

Variables in the example are arrays or previously learned callables. Histories have shape (n,8,3) in [-1,1], readings have shape (n,) and are measured in mm. An actual call with recorded state is provided in replay_example.py. The inference API can import the frozen baseline code without training HOUDINI. The extra baseline fits in run.py are for evaluation. The stage 11 adapter, its unit tests, and the corresponding frozen dependencies reside in baselines/ and prior/. The HOUDINI adaptation has a finite enumeration, neural fitting and frozen reuse. See prior/houdini/README.md. When comparing historical costs, the paired kernel sees all 64 pre-intervention source values even though paired/README.md illustrates the 48-reading API. Its 48 target fitting labels are the same as those for CWM. The old models are not given the eight paired demonstrations.

## Current language interface (E and F)

Use language12.py for the final compiler, and controller12.py only for the earlier C/D compiler. The underlying Language stores reviewed two-argument numerical functions. The new RuleBook stores higher-order programs only after successful use on two out of three distinct validation components. Each group has its own book. A retrieved program accepts a new component and its history. Persist the matching shuffled challenger separately for per-use review. Keep the input pairing and validation identities disjoint. Content addresses protect replay, they do not attest to independence.

    from language12 import Language, RuleBook, bind_source, learn_pair, prepare
    # Fit each component with bind_source as above. Use the right apparatus throughout.
    rule, challenge, diagnostics = learn_pair(historical_pairs)
    book = RuleBook()
    # Three (op, X48, y48, X16, y16) records for different new components
    key = book.validate(rule, challenge, validation_records)
    if key is not None:
        stored = RuleBook(book.export()).get(key)
        review = prepare(stored, challenge, fourth_op, x48, y48, x16)
        predictor, accepted, comparison = review(y16)
        yhat = predictor(independent_x)

A review call evaluates all forecasts from fixed predictions, consumes its 16 labels once, and falls back to the incumbent on failure. Do not select this stricter policy if reproducing the primary scores. The locked experiments assess every proposal against a common older forecast first. The engineering diagnostic additionally requires a meaningful gain on review against five alternatives. The R/P/strict outcomes use held-out test data for evaluation only. In particular, passing the gate cannot certify a strict win.

The source-axis dependence and numerical values are learned. Mounting geometry, interactions, temporal coefficients, and later rank readout weights are learned. We supplied the grammar, including the coordinate/filter family after A and the option of sorting after D. Nothing in these studies shows automatic invention of sorting. C and E redraw already known apparatus types. D and F use new apparatus types, with new draws of the same four test-component families. B only replays the initial vocabulary on a routing task. The simulated readings are not robot measurements.

## Reproduction

Tested in Python 3.13.7, NumPy 2.4.6 with assertions enabled and one BLAS thread in each process. Use an intact extraction to preserve lock hashes. No GPU is necessary. In PowerShell:

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B verify.py
python -B replay_example.py
python -B -m stats.test_stats
python -B paired/dev.py
python -B -m baselines.test_baselines
python -B dev.py
```

A full simulation writes raw records in private/ and overwrites result tables. Use another clean extraction. Its time measurements and platform-dependent numerical hashes can differ. Do not start if private/group*.json already exists.

```powershell
python -B run.py check
python -B run.py run 16
python -B recall.py
python -B audit_replay.py
```

The local seals in frozen.json, exam.json and recall.json identify the experimental code and evaluation designs. The internal checks do not amount to external preregistration. Runtime separation is by function interfaces. The design and operator eligibility were fixed before generating the test laws. Extra diagnostics after scoring are explicitly descriptive.

## Follow-up protocols and audits

Use next/PLAN.md for C and D, order/PLAN.md for E and last/PLAN.md for F. Across all CSVs A and B in the context column mean the two main apparatuses of that experiment, C means unrelated, AB their primary pool excluding C. Read the root results for A/B, and results/C through results/F for subsequent experiments. Rows in profiles are apparatus-level program choices. acquisition logs installations and component errors. Results in sensitivity.csv require the original strict outcome plus the additional comparisons described in each plan. The added E comparisons target the second apparatus only. Scores use millimetres, lower is better. The reference in prior/houdini is a same-interface adaptation. Data budgets and compute vary as described in PLAN.md.

Check the supplied statistics and saved executable forecasts without any raw simulation logs. With the environment variables above, run from the archive root.

    python -B next_check.py C D
    python -B -m order.check
    python -B -m last.check
    python -B controller_test.py C D
    python -B retention.py

For independent regeneration in a second copy, run the original reproduction first and then the following. Use 16 worker processes. Controllers are CPU-only. Do not reuse a folder containing earlier raw logs. SHA-256 manifests refer to the original files and can change after results are regenerated. Verify the intact archive before rerunning.

    python -B -m next.study C run
    python -B -m next.study D run
    python -B -m order.study E run
    python -B -m last.runner
    python -B policy_check.py C D E F
    python -B recall_follow.py C
    python -B recall_follow.py D
    python -B recall_late.py E
    python -B recall_late.py F

Then re-run the follow-up checks. The locked F launcher imported an older two-argument evaluate function over the requested three-argument function. The first launch stopped with TypeError before fitting. last/runner.py restores order.study.evaluate explicitly and has its own hash. The original lock and exam are preserved. No fitting logic or scoring change was made. The E and F recall replays are descriptive. The retention criterion was fixed before F. The C, D and E retention replays are retrospective.

Run python -B diagnosis.py after last.check to replay a post-score mechanistic probe, check the F launch hashes and recompute all later routing summaries. This diagnostic presents an independently specified linear component to the frozen program. Differential response signs use paired positive/negative perturbations at each step. Slotted linkage memory uses the same final zero after opposite preceding pulses. Its numerical findings are descriptive. In the engineering experiment, an operational win is scored against the best of the six reviewed methods in policy_check.py, while the live margin test uses each alternative's pre-fallback prediction and a reviewed incumbent. The two metrics need not coincide. The archived rules are research candidates. retention.csv marks which ones entered the operational book.
