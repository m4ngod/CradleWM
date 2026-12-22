"""Thermal bridge with two independently driven resistive films.

Commands are terminal voltages in V. An ideal bidirectional limiter drops
a fixed threshold voltage before the remainder drives each film. Only
film Joule losses (W) heat a shared insulated plate. A linear thermal
resistance to ambient (K/W) and constant heat capacity give exponential
relaxation under piecewise constant drive. Samples are one second apart.
The hidden trace is the rise above ambient in K, initially zero.

Mode 0 opens the film circuit. Mode 2 records steady state at each drive.
Mode 1 samples after each one-second interval. Five conditioned channels
in V mix drive monitors, film current (A), power and a temperature pickup.
The last pickup has a quadratic temperature calibration.
"""

import numpy as np


# Film thresholds (V), film resistances (ohm), thermal resistance (K/W),
# thermal time constant (s).
_SETTINGS = (
    (0.26, 0.32, 0.85, 1.10, 21.0, 3.4),
    (0.33, 0.28, 1.08, 0.76, 19.5, 2.8),
    (0.30, 0.38, 0.72, 0.92, 22.0, 4.1),
    (0.39, 0.25, 0.89, 1.03, 24.0, 3.2),
    (0.28, 0.36, 1.12, 0.81, 23.5, 2.5),
    (0.35, 0.31, 0.77, 0.97, 18.0, 4.4),
    (0.32, 0.26, 0.91, 0.86, 20.5, 3.8),
    (0.27, 0.34, 1.02, 0.74, 19.0, 3.0),
    (0.37, 0.29, 0.80, 1.14, 25.0, 4.6),
    (0.29, 0.39, 0.95, 0.88, 22.5, 2.7),
    (0.34, 0.27, 1.06, 0.79, 21.5, 3.6),
    (0.31, 0.35, 0.83, 1.00, 24.5, 4.0),
)


def make(j, mode):
    """Return a reset-per-call simulator for setting j and operating mode."""
    if mode not in (0, 1, 2) or not 0 <= j < len(_SETTINGS):
        raise ValueError("Unknown setting or operating mode")
    va, vb, ra, rb, thermal_r, tau = _SETTINGS[j]
    decay = np.exp(-1.0 / tau)

    def simulate(u):
        a, b = u[..., 0], u[..., 1]
        if mode:
            ia = np.sign(a) * np.maximum(np.abs(a) - va, 0.0) / ra
            ib = np.sign(b) * np.maximum(np.abs(b) - vb, 0.0) / rb
        else:
            ia, ib = np.zeros_like(a), np.zeros_like(b)
        pa, pb = ra * ia**2, rb * ib**2
        equilibrium = thermal_r * (pa + pb)
        if mode == 1:
            rise = np.empty_like(equilibrium)
            temp = np.zeros(a.shape[0])
            for t in range(a.shape[1]):
                temp = decay * temp + (1.0 - decay) * equilibrium[:, t]
                rise[:, t] = temp
        else:
            rise = equilibrium

        y = np.stack((
            0.18 + 0.94 * a + 0.37 * b + 0.81 * ia - 0.073 * rise,
            -0.11 - 0.25 * a + 1.03 * b + 0.75 * ib + 0.095 * rise,
            0.04 + 0.63 * (a - b) + 1.45 * (pa - pb) + 0.13 * rise,
            -0.24 + 0.82 * a + 0.54 * b + 0.18 * rise,
            0.29 - 0.58 * a + 0.71 * b - 0.15 * rise - 0.003 * rise**2,
        ), axis=-1)
        return y, rise

    return simulate
