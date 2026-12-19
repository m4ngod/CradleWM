"""Deployment decisions on reserved, paired prediction contrasts.

The challenger and incumbent must be fixed before the same observations
are revealed. All arrays use one contrast unit. sigma is the noise scale
of one measurement, before differencing the two paths.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Decision:
    accept: bool
    reason: str
    n: int
    z: float
    zero_gain: float
    gain: float
    candidate_sse: float
    incumbent_sse: float


def decide(candidate, incumbent, observed, *, triggered=True, sigma=0.35,
           min_gain=0.20, z_min=3.5):
    """Compare fixed predictions on one held-out vector. Ties retain the incumbent.

    The zero-response screen preserves R5b behavior. A second gain screen
    protects whatever predictor is currently deployed. For an exact incumbent
    we define gain as zero for reporting and always retain it. The scores
    are decision heuristics, not p-values. This function does not split data.
    """
    if not all(math.isfinite(x) for x in (sigma, min_gain, z_min)):
        raise ValueError("thresholds must be finite")
    if sigma <= 0 or not 0 <= min_gain < 1 or z_min < 0:
        raise ValueError("require sigma > 0, 0 <= min_gain < 1 and z_min >= 0")
    p, b, y = [np.asarray(x, dtype=np.float64) for x in (candidate, incumbent, observed)]
    if p.ndim != 1 or p.size == 0 or p.shape != b.shape or p.shape != y.shape:
        raise ValueError("expected three equally sized, nonempty vectors")
    if not all(np.isfinite(x).all() for x in (p, b, y)):
        raise ValueError("invalid measurements or predictions")
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        ref = float(np.sum((y - b)**2))
        err = float(np.sum((y - p)**2))
        zero = float(y @ y)
        norm = float(np.linalg.norm(p))
        z = float(p @ y) / (math.sqrt(2) * sigma * max(norm, 1e-12))
        zero_gain = 1.0 - err / max(zero, 1e-12)
        gain = 1.0 - err / ref if ref > 0 else 0.0
    if not all(math.isfinite(x) for x in (z, zero_gain, gain, norm, err, ref, zero)):
        raise ValueError("non-finite evidence statistic")
    if not triggered:
        reason = "not_triggered"
    elif ref == 0.0:
        reason = "perfect_incumbent"
    elif not (z > z_min and zero_gain > min_gain):
        reason = "insufficient_signal"
    elif not (gain > min_gain and err < (1.0 - min_gain) * ref):
        reason = "incumbent_retained"
    else:
        reason = "accepted"
    return Decision(reason == "accepted", reason, int(y.size), z,
                    zero_gain, gain, err, ref)
