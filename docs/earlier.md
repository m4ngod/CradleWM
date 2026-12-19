# When should a world model change its memory or trust its sensor?

These experiments ask two different questions. Does a new memory rule predict
contrasts that the deployed rule missed? Can two individual endpoint readings
teach the model something their difference discards?

## Running the learners

Supply a resettable simulation. Each callback receives one speed history of
41 samples and returns one finite terminal reading in millimetres. Reset to the
same initial conditions on every call and keep object parameters fixed.
The following deterministic example exercises the interfaces.

```python
from cradlewm import guarded, revision

def measure(path):
    state = 0.0
    for speed in path:
        state = 0.88 * state + 0.8 * (speed - 0.6)
    return 110.0 + 13.0 * state

model = revision.experiment(measure, *revision.design(45920))
print(model.record["paths"], model.predict(revision.design(46770)[2]))
words = [[0, 2, 3, 1], [1, 2, 0, 2]]
growth = guarded.experiment(measure, review="eight")
print(growth.accepted, growth.predict(words))
predict, log = guarded.acquire(measure)
print(log["used"], predict(words))
```

All predictions are signed differences, first history minus second. The
Stage 2 predictor takes an array of shape (Q, 2, 41). Stage 3 takes pairs of
symbol sequences of length 4, 6 or 8. Integers 0 through 3 index the four
gestures of the fitted model. Use the same gesture set at test time.

## Stage 2. Reopening a learned rule

The first encounter uses up to 32 readings. A second encounter selects four
blocks of two pairs and reserves four more pairs to challenge the proposal.
The total budget is at most 56 readings. The optional `cost_sensitive=True`
screen can skip the second encounter. The early `revision.revisit` interface
fits scalar recurrences from block contrasts. The later `revision.experiment`
also tests a second lag and allows any block to be chosen first.

The table reports mean absolute error in millimetres on simulated objects.
The final column uses a JEPA feature encoder with an endpoint head.

| Draws and families | Objects | Proposal | Frozen | Comparison | JEPA features |
| --- | ---: | ---: | ---: | --- | ---: |
| A/B hydraulic and flywheel | 768 | 3.1200 | 3.4365 | Refit 2.3238 | 2.7180 |
| C/D hydraulic and flywheel | 480 | 1.7115 | 3.4433 | Without second lag 2.2503 | 2.6096 |
| C/D new family | 240 | 3.1175 | 4.1785 | Without second lag 3.0808 | 3.6454 |

A/B missed the refit criterion. The small advantage over fixed acquisition
(3.1457 mm) also failed the requirement for a positive lower confidence bound
in both draws. C/D used a revised algorithm developed after inspecting A/B.
The lag helped on the revisited families. The new family did slightly better
without it.

## Stage 3. Testing memory growth and observation quality

Each entry below is an equal-weight mean of family errors, each divided by
the error of predicting zero contrast in that family. Lower is better.
The cohorts and protocols differ across rows.

| Draws and ordinary test subset | Method | Relative MAE | Comparisons |
| --- | --- | ---: | --- |
| E/F hidden families | Active transition growth | 0.6089 | Stage 2 0.4342, additive 0.5005 |
| G/H four new families | Joint channels | 0.1772 | Differences 0.2279, stable levels 0.1752 |
| G/H same families, independent pair offsets of SD 10 mm | Joint channels | 0.2273 | Stable levels 1.1753 |
| I/J clean | Guard | 0.2274 | Joint 0.2216, differences 0.2745 |
| I/J command-linked offsets | Guard | 0.2838 | Joint 0.2972, differences 0.2745 |

On E/F, growth failed against both controls. Challenging the candidate on
eight fresh pairs brought error to 0.4415, still above the Stage 2 fit.
On G/H, the joint estimator inferred the reliability of pair means alongside
differences using 24 pairs. The I/J guard compared frozen predictions on
eight additional pairs before refitting on all 32. Both I/J controls also
used 32 pairs. A command-linked distortion can survive this check. The guard
reduced damage relative to joint fitting but lost to differences alone.
The audit assumes independent Gaussian reading noise of SD 0.35 mm and
does not certify the refit.

The figures summarize archived simulation runs. The examples and unit tests
exercise learner behavior independently of private cohort records and simulators.
