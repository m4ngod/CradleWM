"""Five two-input acoustic devices with calibrated terminal pickups."""

import numpy as np


def make(g):
    """Construct a panel. All delay lines and meters reset per call."""
    polarity = 1.0 if g & 1 else -1.0
    tuning = 1.0 if g & 2 else -1.0
    damping = 1.0 if g & 4 else -1.0
    bleed = 0.26 * polarity
    pole_l = 0.46 + 0.08 * tuning
    pole_r = 0.34 - 0.07 * tuning
    attack = 0.68 + 0.08 * damping
    release = 0.21 + 0.045 * damping
    ratio = 2.35 + 0.35 * tuning

    def dry(u):
        u = np.asarray(u, dtype=float)
        if not u.shape[1]:
            return np.zeros((len(u), 5))
        a, b = u[:, -1].T
        l = (1.62 + 0.08 * tuning) * a + bleed * b
        r = (1.62 + 0.08 * damping) * b - bleed * a
        return np.column_stack((l, r, 0.7 * (l + r), 0.7 * (l - r), 0.8 * r - 0.6 * l))

    def compressor(u):
        # One sidechain links the two filtered bands. Meters are referenced
        # to the nominal detector level present at the start of a take.
        l = r = balance = np.zeros(len(u))
        reference = 0.84
        level = slow = np.full(len(u), reference)
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            l = pole_l * l + 0.83 * a + bleed * b
            r = pole_r * r + 0.88 * b - bleed * a
            al, ar = np.abs(l), np.abs(r)
            peak = np.maximum(al, ar) + 0.15 * np.minimum(al, ar)
            step = np.where(peak > level, attack, release)
            level = level + step * (peak - level)
            slow = 0.76 * slow + 0.24 * level
            balance = 0.65 * balance + 0.35 * (al - ar)
        gain = 1.0 / (1.0 + ratio * np.maximum(0.0, level - 0.45))
        return (3.20 * gain * l, 3.20 * gain * r, 5.6 * (level - reference),
                4.9 * balance, 8.2 * (level - slow))

    def monitor(u):
        return np.column_stack(compressor(u))

    def bridge(u):
        # Differential pickups of the same circuit with a rewired meter bus.
        l, r, env, bal, delta = compressor(u)
        return np.column_stack((0.8 * bal - 0.6 * r, -0.8 * l + 0.6 * delta,
                                -0.6 * bal - 0.8 * r, 0.6 * l + 0.8 * delta, -env))

    def cavity(u):
        # Two damped acoustic modes, each represented by a quadrature pair.
        x = y = z = w = np.zeros(len(u))
        decay = 0.71 + 0.04 * damping
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            x, y = (decay * (0.6 * x - 0.8 * y) + a + 0.19 * tuning * b,
                    decay * (0.8 * x + 0.6 * y))
            z, w = (decay * (-0.28 * z - 0.96 * w) + b - 0.22 * polarity * a,
                    decay * (0.96 * z - 0.28 * w))
        return np.column_stack((1.45 * x, 2.35 * y, 1.45 * z, 2.2 * w, x - z))

    def echo(u):
        # Unequal path lengths and a saturating cross-feedback return.
        l = r = prev_l = prev_r = tail = np.zeros(len(u))
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            left = np.tanh(1.3 * a + (0.63 + 0.09 * damping) * polarity * tail)
            right = np.tanh(1.2 * b - (0.73 + 0.08 * tuning) * prev_l)
            l, prev_l, r, prev_r, tail = left, l, right, r, prev_r
        return 1.67 * np.column_stack((l, r, prev_l, prev_r, tail))

    return [dry, monitor, cavity, bridge, echo]
