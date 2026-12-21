# From a failed prediction to a reusable state update

[Short paper](../../paper/short/CradleWM-Short.pdf) · [Long paper](../../paper/long/CradleWM-Long.pdf) · [Study design](PLAN.md) · [Baselines](BASELINES.md) · [Study index](../studies.md)

A simulated actuator can respond differently to identical commands because it retains a history of earlier currents. The learner sees only two commands and five noisy measurements per step. The [search](grow24.py) constructs a recurrent rule, [the learner](run24.py) chooses histories that test it, and the receiving instrument can either use the saved update or fit its own model.

## Try the example

Run these commands from this directory with Python and NumPy. The original study used CPython 3.13.7 and NumPy 2.4.6 on CPU. Keep assertions enabled and retain the distributed line endings.

~~~sh
python -B checkworlds.py
python -B aggregates24.py
python -B replay24.py --example
python -B replay24.py --workers 6
~~~

The example reconstructs the experiment from Figure 1. The initial rule predicts a gap of 0.000 between the final readings, the rival predicts 1.828 and the measured gap is 1.702. The learner saves the rival rule.

The last command rebuilds the source hypotheses and their two possible downstream outcomes directly from the simulator. It evaluates 128 new action pools per fit and checks the resulting policy means against the [three published rows](results/conditional.csv). The individual outcomes stay in memory. The [replay design](../../paper/short/figures/REPLAY.md) describes the noise pairing and the four adjusted intervals. This follow-up varies experiments within 72 fits across 24 settings.

## Read the results

| Summary | Contents |
| --- | --- |
| [Primary](results/primary.csv) | Eight planned comparisons. The difference is CradleWM minus the comparator. The improvement is one minus the error ratio. |
| [By family and task](results/summary.csv) | Sensor and dynamics changes, cross-family visits, memory interventions, recovery and reuse counts. Families a, b and c are the dispenser, harvester and magnetic actuator. |
| [Conditional replay](results/conditional.csv) | Mean history effect, subsequent eight-step error and write rate by action policy. |

S is the source, R changes the sensor coordinates, D also changes dynamics, and X is a different device family. Each destination starts from the same source snapshot. The three prediction comparisons average S, R and D equally. The aggregate check verifies means, gains and the direction rules for the reported intervals. To reconstruct the original sampling intervals, regenerate predictions and scores locally.

## Full simulation and local scoring

Use a fresh checkout with at least 1 GB free. Run the commands below once from this directory. The runner creates a new forecasts folder and the scorer creates a new rescored folder. Adjust the worker count to match the machine.

~~~sh
python -B run24.py forecasts 8
python -B score24.py forecasts rescored
python -B diagnose24.py forecasts rescored
python -B verify24.py rescored
python -B compare24.py rescored
~~~

This builds 72 fits and scores 288 visits. The verification script checks the generated decisions, transfer criteria and paired estimates. The comparison script checks the two published aggregate tables from the original evaluation. The optional command `python -B sensitivity24.py forecasts rescored 6` evaluates the same fits on additional test paths. Differences in numerical libraries can change individual fits. Simulation logs, path arrays and individual scores remain local.

The locked learner, simulators and scoring rules are preserved. The standalone replay and aggregate check are public entry points. Older analysis and figure scripts can require locally generated records.
