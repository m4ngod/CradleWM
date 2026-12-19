"""Small, simulator-only interface to the locked Stage 3 learner. NumPy only.

Each call of measure receives one new 41-sample
speed history and returns one finite scalar after resetting the same object.
The default 48 readings train a candidate. Optional review compares that
candidate with the Stage 2 fit on identical supports. No hardware control.

All readings must use consistent units. As in the locked study, rank and
transition tests assume independent Gaussian read noise with SD 0.35 per
side. Other noise models require recalibration of these diagnostics.
Only 4-symbol histories are measured. Long predictions (e.g., 6 and 8)
are extrapolations. The API does not impose stability beyond this range.
"""
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from .situations import admissible, motor
from .induce import choose, grow, predict as _predict


def _arrays(words):
    x = np.asarray(words)
    if x.ndim == 2:
        x = x[None]
    if (x.ndim != 3 or x.shape[1] != 2 or min(x.shape) < 1
            or x.dtype.kind not in 'iu' or np.any(x < 0) or np.any(x > 3)):
        raise ValueError('Expected integer symbols 0..3 with shape (2,L) or (Q,2,L), L >= 1.')
    return x.astype(np.int64, copy=False)


def _freeze_previous(support, labels, review, gestures):
    """Freeze the Stage 2 alternative before acquiring the reserved review readings."""
    from ..revision import extend, synthesis as previous_synthesis
    from .. import agent, compact
    v = motor(gestures, support)
    original, _, _, info = extend.compete(v, labels, motor(gestures, review))
    which = info['choice']
    if which == 0:
        spec = compact.pick(v, labels)
        if not spec['small']:
            era = agent.fit(v, labels)
    if which == 1:
        row = info['scalar']
        term = (row['cost'], row['terms'], row['drive'])

    def evaluate(words):
        z = motor(gestures, words)
        if which == 0:
            if spec['small']:
                lag = spec['rho'] ** np.arange(z.shape[-1]-2, -1, -1)
                score = agent.features(z) @ spec['b'] @ lag
            else:
                score = agent.update(agent.features(z), era['A'], era['B']) @ era['c']
            return score[:, 0] - score[:, 1]
        if which == 1:
            return previous_synthesis.predict(previous_synthesis.inputs(z), [term])[0]
        k, m, *b = info['lag']
        cur = prev = 0.
        for drive in np.moveaxis(extend.feature(z) @ b, 1, 0):
            cur, prev = (1.-k)*cur + m*(cur-prev) + drive, cur
        return cur

    before = evaluate(review)
    if not np.allclose(before, original, atol=1.e-9, rtol=1.e-9):
        raise ArithmeticError('Stage 2 readout mismatch')
    return evaluate, before, ('refit', 'scalar', 'delay')[which]


@dataclass(frozen=True)
class Investigation:
    """A raw candidate plus an optional independent deployment decision.

    matrices[a] maps [h, 1] to the new state for symbol a, starting at zero.
    Contrast is scale times left minus right terminal first coordinate.
    The matrices always describe the Stage 3 proposal, even after rejection.
    """
    gestures: np.ndarray
    matrices: np.ndarray
    scale: float
    accepted: Optional[bool]
    diagnostics: dict
    _incumbent: Optional[Callable]

    def paths(self, words):
        """Convert coded pairs to sampled commands. Four symbols produce 41 samples."""
        return motor(self.gestures, _arrays(words))

    def predict(self, words, *, candidate=False):
        """Predict left minus right for integer pairs shaped (2,L) or (Q,2,L).

        Return a 1-D array in sensor units. Symbols 0..3 index self.gestures.
        candidate=True bypasses the decision for diagnosis only.
        """
        w = _arrays(words)
        if self.accepted is False and not candidate:
            out = self._incumbent(w)
        else:
            out = _predict((self.matrices[None], self.scale), w)
        if not np.isfinite(out).all():
            raise ArithmeticError('Unstable extrapolation')
        return out


def experiment(measure, *, seed=190079, pool=0, review=None):
    """Fit from 48 single-path readings. The simulator must reset on EACH call.

    review=None returns the candidate without a contest (accepted=None).
    'eight' adds 16 calls, 'uniform4' or 'disagree4' adds 8. The latter
    prioritizes disagreements before receiving any challenge feedback.
    """
    if review not in (None, 'eight', 'uniform4', 'disagree4'):
        raise ValueError('review must be None, eight, uniform4 or disagree4')
    if not callable(measure):
        raise TypeError('measure must be callable')
    gestures, bank, challenge = admissible(seed, pool)
    seen = set()
    def readings(words):
        contrasts = []
        for pair in motor(gestures, words):
            values = []
            for path in pair:
                signature = path.tobytes()
                if signature in seen:
                    raise RuntimeError('Repeated measurement')
                seen.add(signature)
                value = np.asarray(measure(path.copy()))
                if value.ndim or value.dtype.kind not in 'fiu' or not np.isfinite(value):
                    raise ValueError('measure must return a finite real scalar')
                values.append(float(value))
            contrasts.append(values[0]-values[1])
        return np.asarray(contrasts)

    ids, y = choose(bank, lambda group: readings(bank[group]), 'active', seed+pool*1000)
    x = bank[ids]
    models, diag = grow(x, y, True)
    matrices, scale = models[diag['rank']-1]
    diag.update(seed=int(seed), pool=int(pool), ids=ids, support=x.tolist(),
                support_contrasts=y.tolist(), uniform_transition_rejected=diag['fixed_test']>21.666,
                review=review)
    accepted = incumbent = None
    if review is not None:
        new = _predict((matrices, scale), challenge)
        incumbent, old, name = _freeze_previous(x, y, challenge, gestures)
        if review == 'disagree4':
            selection = np.argsort(-abs(new-old))[:4]
        else:
            selection = np.arange(8 if review == 'eight' else 4)
        observed = readings(challenge[selection])
        a = abs(new[selection]-observed)
        b = abs(old[selection]-observed)
        wins = int((a < b).sum())
        accepted = bool(a.mean() < .90*b.mean() and wins > len(a)//2)
        diag.update(previous_type=name, review_indices=selection.tolist(), wins=wins,
                    proposal_review_mae=float(a.mean()), previous_review_mae=float(b.mean()))
    diag.update(calls=len(seen), accepted=accepted)
    state = matrices[0].copy()
    state.setflags(write=False)
    gestures.setflags(write=False)
    return Investigation(gestures, state, float(scale), accepted, diag, incumbent)
