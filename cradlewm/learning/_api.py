"""Public interfaces for a resettable, paired measurement device."""
import numpy as np

from ..guarded.channels import SD
from ..guarded.situations import motor
from . import _stage4
from ._commands import diff, new_plan
from ._diagnostics import investigate
from ._policy import control, open_env, setup
from ._posterior import fitted, forecast, queries


def _read(gestures, measure_pair):
    def read(words):
        values = []
        for pair in motor(gestures, words):
            value = np.array(measure_pair(pair.copy()), dtype=float, copy=True)
            if value.shape != (2,) or not np.isfinite(value).all():
                raise ValueError("Each measurement must return two finite scalar readings")
            values.append(value)
        return np.array(values)

    return read


def _words(q):
    w = np.asarray(q)
    if w.ndim == 2:
        w = w[None]
    if (w.ndim != 3 or not len(w) or w.shape[1] != 2 or w.shape[2] not in (4, 6, 8)
            or w.dtype.kind not in "iu" or np.any(w < 0) or np.any(w > 3)):
        raise ValueError("Expected integer actions in [0, 3] with shape [Q, 2, 4|6|8]")
    return w


def _investigation(measure_pair, seed, pool):
    cfg = new_plan(seed, pool)
    v = cfg["v"]
    x, y, meta = investigate(cfg, _read(v, measure_pair))
    return v, x, y, meta


def diagnose(measure_pair, seed=190079, pool=0):
    """Run the 32-pair direct diagnostic protocol and return the experiment trace.

    The three flags correspond to dependence on earlier commands, interaction
    between the last two actions, and failure of the same command to repeat.
    They are fixed after 30 pairs. The final two pairs check the strongest
    signal, or increase coverage if there was no alarm.
    """
    v, x, y, meta = _investigation(measure_pair, seed, pool)
    return dict(**meta, pairs=len(x), words=x, readings=y, gestures=v)


def learn_diagnostic(measure_pair, seed=190079, pool=0, *, soft=True):
    """Fit a Stage 4 predictor and return (forecast, trace).

    Use soft=False to reproduce the earlier hard switch to differences when
    the repeatability test fails. Both versions use the same measurements.
    """
    v, x, y, meta = _investigation(measure_pair, seed, pool)
    reader = _stage4.soft if soft else _stage4.hard
    _, detail = reader(v, x, y, meta, [x[:1]])

    def predict(pairs):
        return reader(v, x, y, meta, [_words(pairs)])[0]

    trace = dict(**meta, **detail, calls=len(x), pairs=len(x),
                 gestures=v.copy(), words=x.copy())
    return predict, trace


def _learn(measure_pair, seed, pool, price, plan):
    if not np.isscalar(price) or not np.isfinite(price) or price < 0:
        raise ValueError("Price must be nonnegative and finite")
    env = plan(seed, pool)
    x, state, meta = control(env, _read(env["v"], measure_pair), price)

    def predict(pairs):
        return forecast(queries(env, [_words(pairs)]), state)

    trace = dict(**meta, pairs=len(x), words=x.copy(), gestures=env["v"].copy())
    return predict, trace


def learn(measure_pair, seed=23033, pool=0, price=0.004):
    """Fit the primary experiment manager using 24, 28 or 32 measurement pairs.

    Each call receives two resettable 41-sample trajectories and returns two
    scalar endpoints. Set price in normalized RMS uncertainty per added pair.
    A pending diagnostic challenge takes priority over this price. The
    returned function predicts signed left-minus-right differences for action
    histories shaped [Q, 2, L] or [2, L], L in {4, 6, 8}, without sensor calls.
    The trace gives flags in memory, interaction, repeatability order. Target
    0, 1 or 2 indicates a challenge, 3 means further coverage only.
    """
    return _learn(measure_pair, seed, pool, price, setup)


def learn_revised(measure_pair, seed=23033, pool=0, price=0.004):
    """Use the same interface as learn with broader coverage and extra kernels.

    The revised dictionary includes order-invariant counts, time-discounted
    counts and nonlinear summaries of the trajectory.
    """
    return _learn(measure_pair, seed, pool, price, open_env)


CLOCKS = ("native", "prefix", "suffix", "zero")


def select_clock(observed, predictions):
    """Select a time reference using four independent calibration contrasts.

    observed is a vector of four measured differences. Rows of predictions
    are full-history, first-four and last-four forecasts for those pairs.
    Returns a string in CLOCKS. The threshold is a switching heuristic,
    without a multiple-testing guarantee.
    """
    y = np.asarray(observed, dtype=float)
    z = np.asarray(predictions, dtype=float)
    if y.shape != (4,) or z.shape != (3, 4) or not (np.isfinite(y).all() and np.isfinite(z).all()):
        raise ValueError("Expected finite contrasts [4] and candidate predictions [3, 4]")
    z = np.vstack([z, np.zeros(4)])
    loss = np.sum((z - y) ** 2, axis=1)
    best = int(loss.argmin())
    uncertainty = 2 * np.sqrt(2) * SD * np.linalg.norm(z[best] - z[0])
    threshold = max(0.2 * loss[0], 1.645 * uncertainty)
    return CLOCKS[best] if loss[0] - loss[best] > threshold else CLOCKS[0]


def learn_clock(measure_pair, seed=23033, pool=0):
    """Fit 24 four-action pairs, then choose a clock on four eight-action pairs.

    The callback must accept shapes (2, 41) and (2, 77). Calibration costs
    128 actions per side in total, including the initial 24 pairs. Long
    measurements are used solely for selection. Keep calibration_words
    disjoint from scored histories when evaluating the returned predictor.
    """
    env = open_env(seed, pool)
    cfg = env["cfg"]
    short = env["first"]
    read = _read(env["v"], measure_pair)
    state = fitted(env, short, read(short))
    free = np.vstack([cfg["x"], cfg["normal"]]).reshape(-1, 4)
    rng = np.random.default_rng([seed, pool, 812])
    long = free[rng.choice(len(free), 16, replace=False)].reshape(4, 2, 8)
    options = [long, long[:, :, :4], long[:, :, -4:]]
    estimates = forecast(queries(env, options), state).reshape(3, 4)
    clock = select_clock(diff(read(long)), estimates)

    def predict(pairs):
        w = _words(pairs)
        if w.shape[-1] > 4:
            if clock == "zero":
                return np.zeros(len(w))
            if clock == "prefix":
                w = w[:, :, :4]
            elif clock == "suffix":
                w = w[:, :, -4:]
        return forecast(queries(env, [w]), state)

    trace = dict(clock=clock, pairs=28, words=short.copy(), gestures=env["v"].copy(),
                 calibration_words=long.copy(), actions_per_side=128)
    return predict, trace
