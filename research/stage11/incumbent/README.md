# CWM Stage 10 bridge

Run from the directory containing incumbent/ and legacy/. The bridge imports the archived predictor in legacy/. Use the unmodified copy supplied with this experiment and a fresh Python process. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before Python starts.

```python
import incumbent

ids, y = incumbent.acquire(pool, measure)
# If a common experiment supplies ordered 48 histories and outcomes, skip acquisition.
m = incumbent.fit(pool[ids], y, pool=pool, ids=ids)
offers = {name: getattr(m, name) for name in ("program", "full", "kernel")}
pending = {name: f(review_histories) for name, f in offers.items()}
native_review = m.stage(review_histories)
# Only now request the 16 labels, after all methods have committed predictions.
held = read_review()
original = native_review(held)
# For the separate common-review experiment, apply its external rule to pending.
```

## Inputs

The active sampler is the original learner.acquire with 48 distinct measurements in a pool of 192 histories of shape (8, 3). It probes the first eight in order. Its callback receives only the selected index. For a fixed design, pass X and y in acquisition order directly to incumbent.fit. The two optional arguments pool and ids give the archived sparse-event detector the same unlabelled pool as before. If both are omitted, the detector estimates its quantiles from the 48 input histories alone. Report the actual choice. No support, review or test outcome belongs in the unlabelled pool.

## Single-candidate interface

The original protocol can conduct several model comparisons against one 16-vector. To compare methods with exactly one submission each we select a branch using **only the 48 fitting observations**. This adaptation is a distinct arm. The returned functions are proposals awaiting external review.

- Program fits Stage 9 on the first 36 and ranks the available proposal classes, including keep (zero), by RMSE on the final 12. This is the screen already used by Stage 10. It refits on all 48, then chooses the best class available in both fits. Ties follow insertion order, beginning with keep.
- Full also tests the local curve and the Stage 10 projection routine if the original screen triggers. For each prefix and refit, the projection routine itself selects spatial or temporal by its internal score. The best prefix class among shared candidates supplies the single refitted proposal. m.predict delegates to m.full.
- Kernel is the archived raw structured-kernel predictor trained on all 48. It is available independently of the alarm.
- m.info gives the best diagnostic class, its raw RMSE, threshold, alarm, candidate scores and choices. An alarm means RMSE strictly exceeds the larger of 1.75 times the contrast noise SD and 0.15 times the RMS of observations 37 through 48. The same diagnostic is also exposed by m.alarm.

## Archived sequential review

Use m.stage(rx) before releasing labels and call its result once with the same 16-vector as for all other methods. This precomputes the original predictions. The dictionary contains program, curve, full and kernel, each callable, plus keys recording the installed branches. The convenience call m.native(rx, ry) is equivalent for offline replay. Program follows the ordered legacy duels. Curve and then the selected projection must beat the current incumbent on the same observations when the screen triggers. Kernel competes directly with Program without that trigger. These decisions describe the original controller with the specified fitting sequence. They are separate from the one-submission adaptation. Training both routes in one process shares computation, so timing this bridge does not measure standalone latency for any one arm.

## Validation

Run `python -B -m incumbent.test_equivalence` on five generated development examples. It checks the index log, diagnostic values and unchanged offers before and after review. Four native routes and the raw kernel are each compared against legacy/integrated.py on 256 unused histories per case, with absolute tolerance 1e-11. The tests include quiet and triggered alarms, no change, curve and projection decisions. They do not open an experimental generator.

