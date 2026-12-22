"""A check valve feeding a compliant hydraulic accumulator.

Each one-second cycle has a filling stroke and a separate vent stroke.
Two signed servo commands set a supply pressure and a vent pilot pressure
through a linkage. Pressure units are 100 kPa relative to the return line,
volume units are mL. The accumulator has constant compliance of 1 mL per
pressure unit and starts empty. A spring check valve passes only positive
excess head. Linear hydraulic resistance gives exponential approach to
the opening head. A pilot valve and a small permanent leak discharge the
accumulator to return. The hidden trace is the final trapped volume.

Five bridge outputs in V combine linear servo pickup with inlet volume,
outlet volume, final pressure, net piston displacement and mean stroke
pressure. Mode 0 isolates the accumulator. Mode 1 preserves trapped fluid.
Mode 2 empties the chamber externally before each cycle.
"""

import numpy as np


# Cracking pressure, pilot onset, fill conductance per stroke,
# vent conductance per pilot unit per stroke, leakage per stroke, linkage.
_SETTINGS = (
    (0.33, 0.37, 1.85, 1.53, 0.048,  0.19),
    (0.37, 0.32, 1.26, 1.97, 0.060, -0.21),
    (0.36, 0.43, 2.13, 1.32, 0.073,  0.26),
    (0.39, 0.35, 1.55, 1.88, 0.036, -0.13),
    (0.32, 0.40, 1.17, 1.46, 0.055,  0.23),
    (0.35, 0.31, 1.73, 2.21, 0.067, -0.24),
    (0.41, 0.34, 2.32, 1.64, 0.041,  0.17),
    (0.34, 0.42, 1.49, 1.21, 0.084, -0.27),
    (0.38, 0.38, 2.05, 1.75, 0.052,  0.12),
    (0.31, 0.36, 1.33, 2.04, 0.079, -0.16),
    (0.40, 0.33, 1.97, 1.37, 0.045,  0.28),
    (0.33, 0.39, 1.64, 2.13, 0.063, -0.22),
)


def make(j, mode):
    """Return a simulator for setting j in 0..11 and mode in 0..2."""
    if j not in range(12) or mode not in (0, 1, 2):
        raise ValueError("invalid setting or mode")
    crack, onset, fill, vent, leak, linkage = _SETTINGS[j]
    fill_fraction = -np.expm1(-fill)

    def simulate(u):
        """Map independent (N,T,2) command paths to voltages and volume."""
        x, w = u[..., 0], u[..., 1]
        supply = x + linkage * w
        pilot = w - linkage * x
        y = np.stack((
            0.18 + 0.94 * supply - 0.12 * w,
            0.27 + 0.85 * pilot + 0.21 * x,
            0.33 + 0.56 * supply - 0.39 * pilot,
            0.14 + 0.42 * x + 0.63 * w,
            0.48 - 0.38 * x + 0.57 * pilot,
        ), axis=-1)
        volume = np.zeros_like(x)
        if mode == 0:
            return y, volume
        head = supply - crack
        release = -np.expm1(-leak - vent * np.maximum(pilot - onset, 0.0))
        for t in range(x.shape[1]):
            start = volume[:, t - 1] if mode == 1 and t else 0.0
            inlet = fill_fraction * np.maximum(head[:, t] - start, 0.0)
            peak = start + inlet
            outlet = peak * release[:, t]
            end = peak - outlet
            volume[:, t] = end
            y[:, t, 0] -= 1.93 * inlet
            y[:, t, 1] += 2.35 * outlet
            y[:, t, 2] += 2.08 * end
            y[:, t, 3] += 1.47 * (inlet - outlet)
            y[:, t, 4] += 0.62 * (start + peak + end)
        return y, volume

    return simulate
