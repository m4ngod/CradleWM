"""Single-encounter continuous prediction with a reserved four-pair review."""
import numpy as np

from .. import agent, decide
from ._readout import METHODS, _pairs, predict

__all__ = ["METHODS", "learn", "predict"]


def _matched(data, count=None):
    paths = _pairs(data, count)
    displacement = np.diff(agent.area(paths), axis=1)
    release = paths[:, 0, -2:] - paths[:, 1, -2:]
    if np.max(np.abs(displacement)) > 1e-10 or np.max(np.abs(release)) > 1e-10:
        raise ValueError("pair members must match displacement and final two speeds")
    return paths


def learn(warm, pool, review, sensor, *, method="bounded"):
    """Learn a fixed predictor from one resettable object.

    Speed histories are 41 samples in m/s at 20 ms intervals. Supply 8 initial
    paths (8, 41), 256 possible support pairs (256, 2, 41), and 4 disjoint
    review pairs (4, 2, 41). The sensor must reset the object for each path
    and return one finite scalar in mm. The measurement noise model assumes
    a standard deviation of 0.35 mm per reading.

    Return (forecast, trace). The forecast accepts matched path pairs of
    shape (Q, 2, 41) and returns Q signed differences in mm. The incumbent
    predicts zero. A quiet alarm costs 8 calls. Otherwise the learner takes
    16 further readings for fitting and 8 for independent review. Queries
    never invoke the sensor and the review readings do not enter the fit.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    warm = np.array(warm, dtype=float, copy=True)
    if warm.shape != (8, 41) or not np.isfinite(warm).all():
        raise ValueError("expected eight finite warm-up paths of shape (8, 41)")
    pool = _matched(pool, 256).copy()
    review = _matched(review, 4).copy()
    paths = np.vstack([warm, pool.reshape(-1, 41), review.reshape(-1, 41)])
    if len(np.unique(paths, axis=0)) != len(paths):
        raise ValueError("warm-up, candidate and review paths must all be distinct")

    def read(path):
        value = float(sensor(path.copy()))
        if not np.isfinite(value):
            raise ValueError("sensor returned a non-finite reading")
        return value

    def zero(pairs):
        return np.zeros(len(_matched(pairs)))

    initial = np.array([read(path) for path in warm])
    alarm, score = agent.alarm(warm[None], initial[None])
    trace = dict(method=method, alarm=bool(alarm[0]), score=float(score[0]),
                 calls=8, adopted=False, indices=[])
    if not alarm[0]:
        return zero, trace

    # The selector observes paired differences, even when the predictor
    # below uses the levels of both sensor readings.
    features = agent.diffs(agent.features(pool))
    smooth = agent.gram(features, features)
    flat = agent.matrix(features)
    direct = flat @ flat.T
    indices, values = [], []
    for _ in range(8):
        contrasts = np.array([a - b for a, b in values])
        index = agent.select(smooth, direct, indices, contrasts)
        indices.append(int(index))
        values.append([read(path) for path in pool[index]])
    support = pool[indices]
    observations = np.array(values)

    def forecast(pairs):
        return predict(support, observations, _matched(pairs), method=method)

    candidate = forecast(review)
    observed = np.array([read(a) - read(b) for a, b in review])
    decision = decide(candidate, np.zeros(4), observed)
    trace.update(calls=32, adopted=bool(decision.accept), indices=indices, reason=decision.reason)
    return (forecast if decision.accept else zero), trace

