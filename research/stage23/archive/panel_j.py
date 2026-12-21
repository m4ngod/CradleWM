"""Dimensionless material specimens driven by two components of applied stress."""

import numpy as np


def _last(u):
    if u.shape[1]:
        return u[:, -1, 0], u[:, -1, 1]
    return np.zeros(len(u)), np.zeros(len(u))


def _instrument(response):
    def measure(u):
        return np.stack(response(np.asarray(u, dtype=float)), axis=1)

    return measure


def make(g):
    """Build independent, reset-on-call instruments for material lot g."""
    tilt = (0.26, -0.32, 0.41, -0.23, -0.39, 0.31, -0.27, 0.36)[g]
    axial = (g % 4 - 1.5) / 1.5
    transverse = 1.0 if g >= 4 else -1.0

    def elastic(u):
        x, y = _last(u)
        a = 1.68 * (x + 0.5 * tilt * y)
        b = (1.7 + 0.15 * axial) * (y + 0.5 * tilt * x)
        return a, b, 0.7 * (a + b), 0.7 * (a - b), 0.85 * b - 0.5 * a

    # Two grain families have distinct switching thresholds. Each increment
    # closes a fraction of the excess stress outside the pinned interval.
    # Backstress is evaluated for both families before either one moves.
    width_p = 0.37 + 0.05 * axial
    width_q = 0.45 + 0.04 * transverse
    rate = 0.73 - 0.06 * axial
    coupling = 0.19 + 0.04 * transverse

    def transform(u):
        p, q = np.zeros((2, len(u)))
        for x, y in u.transpose(1, 2, 0):
            a = x + tilt * y - p - coupling * q
            b = y - tilt * x - q - coupling * p
            p = p + rate * (a - np.clip(a, -width_p, width_p))
            q = q + rate * (b - np.clip(b, -width_q, width_q))
        x, y = _last(u)
        return x, y, p, q

    def longitudinal(u):
        x, y, p, q = transform(u)
        return (1.1 * x + 1.6 * p, 1.1 * y + 1.6 * q,
                3.2 * p + 1.15 * q, 3.25 * q - 1.0 * p, 12.0 * p * q)

    def oblique(u):
        x, y, p, q = transform(u)
        # Rotated strain gauges and a different optical analyzer angle.
        return (1.4 * q - 2.9 * p, 0.9 * x - 0.8 * y + 1.5 * p,
                -1.1 * y - 1.8 * q, 2.55 * p + 2.8 * q,
                6.25 * (p * p - q * q))

    def flexural(u):
        # Damped bending modes with distinct restoring forces.
        a, b, va, vb = np.zeros((4, len(u)))
        for x, y in u.transpose(1, 2, 0):
            va = 0.57 * va + (0.52 + 0.06 * axial) * (x + tilt * y - a)
            vb = 0.63 * vb + (0.81 + 0.05 * transverse) * (y - tilt * x - b)
            a, b = a + va, b + vb
        return 2.1 * a, 1.5 * b, 2.5 * va, 1.55 * vb, 1.2 * (a + b)

    def network(u):
        # Broken contacts increase compliance. Unloaded contacts heal, and
        # deformation relaxes with a lag even after the contacts recover.
        a, b, broken = np.zeros((3, len(u)))
        for x, y in u.transpose(1, 2, 0):
            load = (x * x + y * y) * (0.4 + 0.03 * axial)
            broken = (0.81 + 0.04 * transverse) * broken + load * (1 - broken)
            compliance = 0.5 + 1.3 * broken
            a = 0.56 * a + 0.44 * compliance * x
            b = 0.64 * b + 0.36 * compliance * y
        x, y = _last(u)
        return 2.25 * a, 2.6 * b, 1.8 * (x - a + b), 1.9 * (y - b - a), 6.4 * a * b

    return [_instrument(f) for f in (elastic, longitudinal, flexural, oblique, network)]
