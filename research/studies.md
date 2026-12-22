# Studies 14–30

[Stage 30 paper](../paper/stage30/CradleWM-Stage30.pdf) · [Code and reproduction](stage30/README.md) · [All controls](stage30/Table-S1.pdf) · [Main contrasts](stage30/expected/main/primary.csv)

## From diagnosis to learning a new rule

The learner can test whether an instrument needs memory by comparing identical commands under different histories. In the first three-device study, fixed candidates yielded 93 correct memory diagnoses and 12 matching two-site successes in 96 dynamic trials. Stage 30 trains successors on the challenge responses themselves. Its six new simulated designs supply a separate confirmation grid.

| Stage | Experiment and evidence |
| --- | --- |
| 26–27 | Graph-search benchmark, mechanism construction and intervention studies. The second [historical archive](stage30/previous-study.zip) is nested as `previous-study.zip` inside the first. Each has its own README. |
| 28–29 | [Crossed-pair study and independent replay](stage30/previous-study.zip), including initial diagnoses, recipient decisions and the fitted-candidate analysis. |
| 30 | [Protocol](stage30/PROTOCOL.md), [revision](stage30/revision.py), [six simulators](stage30/worlds/), [prespecified analysis](stage30/stats30.py), [audit](stage30/audit30.py) and [functional check](stage30/functions30.py). |

Run `python -B research/verify_stage30.py` for a quick integrity and aggregate check. Run `python -B research/stage30/reproduce.py 6` in a fresh checkout for the full Stage 30 replay. The three historical devices are development data. Only the six new devices enter the five primary tests.

## Earlier studies through Stage 25

[Short paper · 13 pages](../paper/short/CradleWM-Short.pdf) · [Long paper · 71 pages](../paper/long/CradleWM-Long.pdf) · [Stage 25](stage25/README.md) · [Stage 24](stage24/README.md) · [Earlier studies](README.md)

The short paper examines how one learner can challenge its predictions and carry a corrected rule to another instrument. The long paper traces how the architecture developed. The studies use different devices, measurement budgets and definitions of success.

### Run the combined public checks

From the repository root, choose either command with Python and NumPy. The reference environment used Python 3.13.7 and NumPy 2.4.6 on CPU.

~~~sh
python -B research/verify_studies.py
python -B research/verify_studies.py --replay
~~~

Both commands verify [file hashes](studies.sha256), code locks, simulators, aggregate calculations and selected examples. The second also regenerates the 9,216 conditional experiments in the original three-family comparison. For the six-family study the default checks verify 87 aggregate comparisons and replay one fit. The [Stage 25 guide](stage25/README.md) gives the full acquisition and analysis commands.

### Index through Stage 25

| Stage | Question | Code or design | Summary |
| --- | --- | --- | --- |
| 14 | Can one learner choose experiments and construct programs on different devices? | [Thermal example](stage14/demo14.py) | [Primary comparisons](stage14/results/primary.csv) |
| 15 | Which part of an instrument model should change? | [Learner](stage15/cradle15.py) | [Component transfer](stage15/extra/transfer_summary.csv) |
| 16 | How does a library of programs evolve across devices? | [Protocol](stage16/PLAN.md) | [Primary comparisons](stage16/results/primary.csv) |
| 17 | Which structures survive a new sequence? | [Protocol](stage17/PLAN.md) | [Memory](stage17/results/memory.csv) |
| 18 | How do measurement budgets affect learning? | [Protocol](stage18/PLAN.md) | [Mechanisms](stage18/results/mechanisms.csv) |
| 19 | Which learning behaviors occur across streams? | [Protocol](stage19/PLAN.md) | [Counts](stage19/results/new/counts.csv) |
| 20 | Can a learner align and combine modules from different devices? | [Alignment](stage20/src/align20.py) | [Comparisons](stage20/results/main/primary.csv) |
| 20 follow-up | How much does composition contribute under matched histories? | [Design](stage20_review/PLAN.md) | [Factorial analysis](stage20_review/results/factorial.csv) · [Held-out contrasts](stage20_review/results/contrasts.csv) |
| 21 | Can a learner build a rule after existing candidates fail? | [Design](stage21/PLAN.md) | [Contrasts](stage21/results/main/contrasts.csv) |
| 22 | What changes when model selection and refitting use separate passes? | [Refit design](stage21b/SECOND.md) | [New mechanisms](stage21b/results/full/contrasts_mn.csv) |
| 23 | Which actions distinguish competing physical explanations? | [Action selection](stage23/intervene.py) | [Probes](stage23/results/main/probes.csv) · [Follow-up](stage23/results/followup/tests.csv) |
| 24 | Does a tested correction improve later predictions? | [Working example](stage24/README.md) | [Main contrasts](stage24/results/primary.csv) · [Replay](stage24/results/conditional.csv) |
| 25 | Which rules survive a change of instrument? | [Learner](stage25/learner.py) · [Design](stage25/PLAN.md) | [40 contrasts](stage25/contrasts.csv) · [Family means](stage25/summary.json) |
| 25 direction | Does challenging the current leader improve adoption? | [Design](stage25/DIRECTION.md) | [16 contrasts](stage25/direction.json) |
| 25 replication | Which rules should be adopted under a fixed quota? | [Fresh acquisition](stage25/REPLICATION.md) | [31 contrasts](stage25/replication.json) · [Post hoc shuffle](stage25/diagnosis.json) |

Stage 22 retains its original directory name `stage21b`. The Stage 14 baseline uses code in the sibling Stage 11 directory. The Stage 20 follow-up uses Stage 20's modules.

This update distributes manuscript sources, research code, protocols and aggregate tables. Individual evaluations, fitted records and original measurements are excluded. Some historical scripts expect local intermediate files from the corresponding training and scoring runs. The commands above work directly from a checkout. Keep each experiment in its own working directory when generating results.
