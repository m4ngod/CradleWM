"""One object, one current predictor. A fresh challenge for each update."""
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from . import agent, compact
from .competition import Decision, decide


def _array(value, shape):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"expected finite array of shape {shape}")
    return result


def _pairs(value, n):
    v = _array(value, (n, 2, 41))
    if (np.max(np.abs(agent.area(v[:, 0]) - agent.area(v[:, 1]))) > 1e-10
            or np.max(np.abs(v[:, 0, -2:] - v[:, 1, -2:])) > 1e-10
            or np.max(np.abs(v[..., 0])) > 1e-10):
        raise ValueError("paired paths must match displacement and terminal samples and start at rest")
    return v


def _zero(v):
    return np.zeros(len(v))


def fit_candidate(train, outcomes):
    """Return a predictor of left-minus-right endpoint contrasts in mm."""
    v = _pairs(train, 8)
    y = _array(outcomes, (8,))
    choice = compact.pick(v, y)
    if choice['small']:
        def scalar(paths):
            scores = compact.score_one(choice, paths)
            return scores[:, 0] - scores[:, 1]
        return scalar
    model = agent.fit(v, y)
    return lambda paths: agent.predict(model, paths)[0]


def fit_fir(train, outcomes):
    """Optional smooth finite impulse response predictor for comparison."""
    model = agent.fit(_pairs(train, 8), _array(outcomes, (8,)))
    return lambda paths: agent.predict(model, paths)[1]


@dataclass(frozen=True)
class Review:
    alarm_score: float
    selected: Tuple[int, ...]
    decision: Optional[Decision]
    incumbent: Tuple[float, ...] = ()
    candidate: Tuple[float, ...] = ()
    observed: Tuple[float, ...] = ()


class CradleWM:
    """Single-object deployment. Use a fresh instance for each new object.

    An incumbent is a fixed callable on (n, 2, 41) arrays. The default
    predicts zero contrast. A rejection leaves the current callable in place.
    Call update serially, with independent measurements and new paths.
    """
    def __init__(self, incumbent: Optional[Callable] = None):
        self._current = _zero if incumbent is None else incumbent
        self._history = []
        self._used = set()
        self._busy = False

    @property
    def history(self):
        return tuple(self._history)

    def predict(self, paths):
        v = _pairs(paths, len(paths))
        return _array(self._current(v), (len(v),))

    def update(self, warm, pool, challenge, measure):
        """Measure one 41-sample velocity path at a time, returning mm.

        Supply 8 warm paths, at least 8 training pairs, and 4 reserved
        challenge pairs. At most 32 calls. No challenge outcomes are used
        in fitting. Use an independent final test set to estimate performance.
        A failed measurement consumes the design to prevent silent retesting.
        """
        if self._busy:
            raise RuntimeError("recursive updates are not supported")
        self._busy = True
        try:
            return self._run(warm, pool, challenge, measure)
        finally:
            self._busy = False

    def _run(self, warm, pool, challenge, measure):
        w = _array(warm, (8, 41))
        if len(pool) < 8:
            raise ValueError("at least eight pool pairs required")
        v = _pairs(pool, len(pool))
        h = _pairs(challenge, 4)
        paths = np.concatenate((w, v.reshape(-1, 41), h.reshape(-1, 41)))
        keys = {tuple(row) for row in paths}
        if len(keys) != len(paths) or keys & self._used:
            raise ValueError("repeated path within or across designs")
        self._used.update(keys)

        def read(path):
            return _array(measure(path.copy()), ()).item()

        def difference(pair):
            return read(pair[0]) - read(pair[1])

        observed = np.array([read(path) for path in w])
        triggered, score = agent.alarm(w[None], observed[None])
        if not triggered[0]:
            review = Review(float(score[0]), (), None)
            self._history.append(review)
            return review

        x = agent.diffs(agent.features(v))
        g = agent.gram(x, x)
        k = agent.matrix(x) @ agent.matrix(x).T
        indices, labels = [], []
        for _ in range(8):
            index = agent.select(g, k, indices, np.asarray(labels))
            indices.append(index)
            labels.append(difference(v[index]))
        propose = fit_candidate(v[indices], labels)
        # Freeze both prediction vectors before observing either path of pair 1.
        b = self.predict(h)
        p = _array(propose(h.copy()), (4,))
        y = _array([difference(pair) for pair in h], (4,))
        decision = decide(p, b, y)
        review = Review(float(score[0]), tuple(indices), decision,
                        tuple(map(float, b)), tuple(map(float, p)), tuple(map(float, y)))
        if decision.accept:
            self._current = propose
        self._history.append(review)
        return review
