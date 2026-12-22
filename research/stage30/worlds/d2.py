"""Two opposed pushrods driving a sprung carriage through slotted links.

Each command specifies a rod displacement in mm. Slots allow free travel
about zero before either flank transmits motion. Ideal followers subtract
their signed strokes to set the anchor of a linear spring. The carriage
starts centered and at rest. A tick lasts one second. Each tick applies
viscous momentum loss, a spring impulse and then a drift at the new speed.
The trace records carriage displacement (mm) and velocity (mm/s).

The five bridge voltages (V) combine direct rod pickups with anchor travel,
carriage motion and spring strain. Mode 0 disconnects both followers.
Mode 2 allows full settling at every sample. Mode 1 retains inertia.
"""

import numpy as np


# Left and right half-clearance (mm), right lever ratio, spring stiffness
# per unit mass (1/s^2), momentum retention per tick, pickup gain (V/mm).
_SETTINGS = (
    (0.29, 0.36, 0.92, 0.42, 0.74, 1.10),
    (0.35, 0.27, 1.08, 0.50, 0.69, 0.98),
    (0.32, 0.41, 1.15, 0.37, 0.80, 1.16),
    (0.39, 0.31, 0.84, 0.57, 0.73, 1.22),
    (0.26, 0.33, 1.03, 0.45, 0.78, 0.94),
    (0.37, 0.39, 0.98, 0.62, 0.65, 1.08),
    (0.31, 0.28, 0.79, 0.39, 0.76, 1.14),
    (0.42, 0.30, 1.18, 0.53, 0.71, 1.02),
    (0.28, 0.38, 1.11, 0.48, 0.82, 0.91),
    (0.33, 0.35, 0.87, 0.60, 0.68, 1.19),
    (0.40, 0.26, 0.95, 0.35, 0.79, 1.25),
    (0.30, 0.32, 1.05, 0.55, 0.75, 1.05),
)


def _stroke(rod, clearance):
    return np.sign(rod) * np.maximum(np.abs(rod) - clearance, 0.0)


def make(j, mode):
    """Return a reset-per-call simulator for setting j and operating mode."""
    if mode not in (0, 1, 2) or not 0 <= j < len(_SETTINGS):
        raise ValueError("Unknown setting or operating mode")
    left, right, ratio, stiffness, retention, gain = _SETTINGS[j]

    def simulate(u):
        a, b = u[..., 0], u[..., 1]
        anchor = np.zeros_like(a)
        if mode:
            anchor = _stroke(a, left) - ratio * _stroke(b, right)
        x = np.zeros_like(a)
        v = np.zeros_like(a)
        if mode == 1:
            pos = np.zeros(a.shape[0])
            speed = np.zeros_like(pos)
            for t in range(a.shape[1]):
                speed = retention * speed + stiffness * (anchor[:, t] - pos)
                pos = pos + speed
                x[:, t], v[:, t] = pos, speed
        elif mode == 2:
            x = anchor

        y = np.stack((
            0.10 + 1.18 * a - 0.28 * b + gain * 0.66 * anchor,
            -0.06 + 0.21 * a + 1.10 * b - gain * 0.93 * x,
            0.23 + 0.72 * (a + b) + gain * (1.40 * x + 0.35 * v),
            0.05 + 0.82 * (b - a) + gain * (1.75 * v + 0.52 * anchor),
            -0.13 + 0.93 * a + 0.32 * b + gain * 1.26 * (anchor - x),
        ), axis=-1)
        return y, np.stack((x, v), axis=-1)

    return simulate
