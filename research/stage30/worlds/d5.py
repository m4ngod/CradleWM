"""Threshold vapor uptake in a porous film on a temperature-controlled stage.

The commands set vapor pressure (10 + 4*u0 kPa) and temperature
(295 + 5*u1 K). The film fills only above a local pressure threshold
10 + 4*(onset + thermal*u1) kPa. Excess pressure in units of 4 kPa sets
the capture rate per vacant site. Occupied sites empty at a fixed rate.
The gas feed maintains pressure and the temperature is held constant
during each one-second dwell. Each path starts with a dry film.

The hidden trace is the occupied fraction q. Mode 0 reads a dry reference.
Mode 2 reads equilibrium at each setpoint. Mode 1 integrates first-order
site kinetics exactly over each dwell and samples at its end. The five
outputs in volts measure frequency shift, capacitance, optical transmission,
resistance and film stress. Each has linear pressure and thermal pickup.
"""

import numpy as np


# Onset, thermal slope, capture and release rates (1/s at unit drive),
# full-film optical depth and relative film thickness.
_FILMS = (
    (0.354, 0.41, 1.42, 0.105, 1.58, 1.04),
    (0.391, 0.55, 1.89, 0.148, 1.26, 0.94),
    (0.320, 0.28, 1.33, 0.082, 1.82, 1.12),
    (0.420, 0.66, 1.67, 0.127, 1.35, 1.18),
    (0.367, 0.46, 2.10, 0.166, 1.47, 0.91),
    (0.352, 0.34, 1.58, 0.094, 1.70, 1.15),
    (0.411, 0.61, 1.25, 0.116, 1.95, 1.08),
    (0.306, 0.24, 1.75, 0.158, 1.22, 1.02),
    (0.384, 0.51, 1.51, 0.078, 1.63, 0.98),
    (0.342, 0.37, 1.97, 0.135, 1.76, 1.10),
    (0.437, 0.70, 1.82, 0.087, 1.41, 0.96),
    (0.376, 0.49, 1.38, 0.143, 1.89, 1.16),
)


def make(j, mode):
    """Return a resettable batch simulator for film j and mode 0, 1 or 2."""
    if not 0 <= j < len(_FILMS) or mode not in (0, 1, 2):
        raise ValueError("Expected film 0..11 and mode 0, 1 or 2")
    onset, thermal, capture, release, depth, thickness = _FILMS[j]

    def simulate(u):
        u = np.asarray(u, dtype=np.float64)
        p, temp = u[..., 0], u[..., 1]
        q = np.zeros_like(p)
        if mode:
            arrival = capture * np.maximum(p - thermal * temp - onset, 0.0)
            total = arrival + release
            equilibrium = arrival / total
            if mode == 2:
                q = equilibrium
            else:
                fraction = -np.expm1(-total)
                loaded = np.zeros(p.shape[0], dtype=np.float64)
                for t in range(p.shape[1]):
                    loaded += fraction[:, t] * (equilibrium[:, t] - loaded)
                    q[:, t] = loaded
        mass = thickness * q
        y = np.stack((
            0.24 + 0.57 * p - 0.43 * temp - 1.63 * mass,
            -0.12 + 0.79 * p + 0.35 * temp + 1.17 * mass,
            1.31 * np.exp(-depth * mass) + 0.12 * p - 0.14 * temp,
            0.42 - 0.33 * p + 0.94 * temp + 1.24 * mass,
            -0.28 + 0.70 * p - 0.58 * temp + 0.96 * mass,
        ), axis=-1)
        return y, q

    return simulate
