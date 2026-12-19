"""Experimental two-encounter API for simulated systems with reset and terminal readings.
The client supplies one function measure(path) -> travel in mm. Never operate hardware directly.
"""
from dataclasses import dataclass
import numpy as np
from .. import CradleWM, agent, decide
from ..learner import _pairs, _array
from .actions import bank
from .extend import allocate, compete, initiate, lag_kernel, feature
from .discover import refit
from . import synthesis as syn


@dataclass(frozen=True)
class Investigator:
    predict: object
    record: dict


def experiment(measure, warm, prior, old_review, actions, challenge, *, cost_sensitive=False):
    """Return a fitted signed-contrast predictor and compact audit trace for one object."""
    w = _array(warm, (8, 41))
    p = _pairs(prior, 256)
    first = _pairs(old_review, 4)
    blocks = _array(actions, (72, 2, 2, 41))
    h = _pairs(challenge, 4)
    unique = np.concatenate([w, p.reshape(-1, 41), first.reshape(-1, 41), blocks.reshape(-1, 41), h.reshape(-1, 41)])
    if len({u.tobytes() for u in unique}) != len(unique):
        raise ValueError('Duplicate trials')
    if np.any((unique < -1e-09) | (unique > 1.600000001)):
        raise ValueError('Out of simulated range')
    if np.max(abs(np.diff(agent.diffs(agent.features(blocks[:24])), axis=1))) > 1e-09:
        raise ValueError('First 24 blocks must have identical local input contrasts')
    measurements = []

    def scalar(v):
        val = _array(measure(v.copy()), ()).item()
        measurements.append(val)
        return val

    def read_pairs(x):
        return np.array([scalar(a) - scalar(b) for a, b in x])
    baseline = CradleWM()
    r = baseline.update(w, p, first, scalar)
    ask = initiate(r, baseline.predict(first))
    log = {'initial_calls': len(measurements), 'initial_accept': bool(r.decision and r.decision.accept), 'initial_support': list(r.selected), 'would_request_more': ask}
    if cost_sensitive and (not ask):
        log.update(paths=len(measurements), adopted=False, reason='no_second_investigation')
        return Investigator(baseline.predict, log)
    x0 = p[np.asarray(r.selected, dtype=int)]
    y0 = np.subtract(*np.asarray(measurements[8:24]).reshape(-1, 2).T)
    x, y, detail = allocate(blocks, x0, y0, baseline.predict, lambda j: read_pairs(blocks[j]), 'free', 0)
    prediction, _, _, rule = compete(x, y, h)
    current = baseline.predict(h)
    # No fitting or model selection reads the labels of this challenge.
    decision = decide(prediction, current, read_pairs(h), triggered=detail['alarm'])
    log.update(paths=len(measurements), adopted=decision.accept, reason=decision.reason, experiment=detail, program=rule)
    if not decision.accept:
        return Investigator(baseline.predict, log)

    def predictor(query):
        v = _pairs(query, len(query))
        if rule['choice'] == 0:
            return refit(x, y, v)
        if rule['choice'] == 1:
            row = rule['scalar']
            return syn.predict(syn.inputs(v), [(row['cost'], row['terms'], row['drive'])])[0]
        terms = np.asarray(rule['lag'])
        return feature(v) @ terms[2:] @ lag_kernel(terms[None, :2])[0]
    return Investigator(predictor, log)


def design(seed):
    """A self-contained new design. Supply the same generation conventions as the cohort runner."""
    from .paths import review_pairs
    r = np.random.default_rng([seed, 1])
    w = agent.prep(r, 1)[0]
    p = agent.pairs(r, 256)
    first = agent.pairs(r, 4)
    return (w, p, first, bank(np.random.default_rng([seed, 4])), review_pairs(seed))
