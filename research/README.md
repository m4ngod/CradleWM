# CradleWM research

[Studies 14–30 and verification commands](studies.md) · [Short edition](../paper/short/CradleWM-Short.pdf) · [Long edition](../paper/long/CradleWM-Long.pdf) · [Latest experiment](stage30/README.md)

## Stage 30 · Active falsification and revision

[Read the paper](../paper/stage30/CradleWM-Stage30.pdf) · [Reproduce](stage30/README.md) · [Primary contrasts](stage30/expected/main/primary.csv) · [All 18 conditions](stage30/Table-S1.pdf)

The learner uses the same history contrast to choose a question and learn a state equation. Run `python -B research/verify_stage30.py` from the repository root to check the release. The [study index](studies.md) links the earlier studies and their own protocols.

## Studies 11–13


[Stage 13 preprint](https://github.com/m4ngod/CradleWM/blob/4c18f31b5968c0f7f31e56a93c7a123e77e8c789/CradleWM-1.0-Preprint.pdf) · [Editable paper and earlier studies](../paper/README.md) · [Repository](../README.md)

Start with two pots. Paint the first one. Try to glaze the second one before firing, when the glaze cannot stick. The instruments give exactly the same four readings. When the pots leave the kiln, one scores 1 and the other 2. A useful model must keep a distinction it cannot read from the current output.

## Replay the example

Run the following from the repository root with Python and NumPy. The development configuration used Python 3.13.7 and NumPy 2.4.6. The checks run on CPU without downloads or a service. Keep Python assertions enabled.

```shell
python -B research/trace.py
python -B research/verify.py
python -B paper/scripts/check.py
```

The first command checks the 64 saved models for two later families by traversing the reachable combinations of simulator state and learned registers. It prints the pottery example in Appendix Y. The second runs 22 offline checks of the three studies, including their original study-specific integrity checks. The third checks the historical evidence and the paper release manifest. These commands do not retrain all methods. The stage guides describe full simulation reruns. Use a fresh checkout for reruns because they can replace reference outputs. Preserve the byte-level line endings for the release manifests.

The [offline lab in Chinese](stage13/CradleWM-Stage13-Lab.html) works by opening the downloaded HTML file in a browser. The two programs run locally.

## Reading the studies

| Question | Protocol and code | Evidence |
| --- | --- | --- |
| Where should a calculation change? | [Prior experiments](../paper/README.md) · [63-site comparison](../paper/matched/PLAN.md) | [Location means](../paper/matched/means.csv) · [Control outcomes](../paper/stage10/out/control.csv) |
| Can a learner propose a new edit? | [Stage 11 guide](stage11/README.md) · [Initial design](stage11/PLAN.md) · [HOUDINI adaptation](stage11/houdini/README.md) · [Follow-up](stage11/follow/PLAN.md) | [Eight contrasts](stage11/results/primary.csv) · [Revised search](stage11/results/b_tests.csv) · [Rule calls](stage11/results/b_edits.csv) |
| Is the new operation useful when moved? | [Stage 12 guide](stage12/README.md) · [Calibration and rule search](stage12/cradle12.py) | [Trial D](stage12/results/D/primary.csv) · [Trial F](stage12/results/F/primary.csv) · [Strict margins](stage12/results/F/rates.csv) · [Retention](stage12/results/F/retention.csv) |
| Can an error reveal a missing state? | [Stage 13 guide](stage13/README.md) · [Register compiler](stage13/discover.py) · [Motion](stage13/physical/README.md) | [Probe controls](stage13/results/stress.csv) · [Extra probes](stage13/results/practical.csv) · [Spring pairs](stage13/physical/crossings.csv) · [Storage costs](stage13/results/value.csv) |

The accompanying Chinese reports follow the original order of the work. The English paper contains the combined analysis and the register trace.

- [CradleWM-Stage11-Research-ZH.pdf](reports/CradleWM-Stage11-Research-ZH.pdf)
- [CradleWM-Stage12-Research-ZH.pdf](reports/CradleWM-Stage12-Research-ZH.pdf)
- [CradleWM-Stage13-Research-ZH.pdf](reports/CradleWM-Stage13-Research-ZH.pdf)

## How to interpret the results

- Stage 11 matches fitting, review and evaluation measurements. Its finite enumerative HOUDINI adaptation differs from the original implementation. Compute and prior knowledge differ across arms. The revised learner saw the earlier failure before the follow-up on new objects.
- Stage 12 separates the fitted response of a component from the calculation that calls it. Trials A, D and F introduced new apparatus designs after each learner freeze. C and E revisit known designs. B studies retrieval. A gain over the paired kernel need not be a gain over the previous compiler.
- Stage 13 uses two distinct interfaces. A resettable finite system can be checked exactly after fitting. Continuous motion is evaluated on sampled histories. The recurrence family was expanded by researchers after a failed first test. The retention study counts measurements saved when instruments return. Its cost rule is supplied.
- The study-specific locks track internally frozen files. They do not establish an independent timestamp or external replication. Public distribution manifests cover the shared files. The simulator code, protocols, fitted programs and score tables support inspection of the experiments. Private review notes, raw measurement logs and historical neural checkpoints are excluded.
