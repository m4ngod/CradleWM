"""Photochromic film between two switched light sources and weak probes.

One step is one second. Full-wave drivers accept signed, dimensionless
commands and illuminate only above a cutoff. Excess amplitude squared
sets photon flux relative to the flux at full drive. UV light converts
clear sites to colored sites. Red light and thermal relaxation reverse
that transition. Sites are independent with constant first-order rates
within an exposure. The hidden trace is the colored fraction at its end.

Five detector voltages in V include linear pickup from the drivers plus
two probe transmission losses, UV-excited fluorescence, red absorption
and a differential optical density signal. Probes do not switch sites.
Mode 0 shutters both sources with a clear film. Mode 1 reuses the same
film along each path. Mode 2 advances to fresh clear film every step.
"""

import numpy as np


# UV and red cutoffs, full-flux forward and reverse rates in 1/s,
# thermal rate in 1/s, optical depth at complete coloration.
_SETTINGS = (
    (0.29, 0.34, 2.10, 1.12, 0.055, 1.76),
    (0.36, 0.26, 1.38, 1.56, 0.037, 2.19),
    (0.32, 0.38, 1.76, 0.91, 0.093, 1.48),
    (0.25, 0.33, 1.29, 1.84, 0.048, 2.36),
    (0.38, 0.31, 2.53, 1.31, 0.076, 1.95),
    (0.34, 0.28, 1.93, 1.71, 0.064, 1.62),
    (0.26, 0.39, 1.51, 1.28, 0.104, 2.07),
    (0.31, 0.27, 2.28, 0.85, 0.083, 1.39),
    (0.35, 0.36, 1.63, 1.97, 0.041, 2.52),
    (0.28, 0.32, 2.39, 1.47, 0.097, 1.84),
    (0.37, 0.30, 2.01, 1.05, 0.052, 2.25),
    (0.30, 0.35, 1.45, 1.69, 0.069, 1.59),
)


def make(j, mode):
    """Return a simulator for setting j in 0..11 and mode in 0..2."""
    if j not in range(12) or mode not in (0, 1, 2):
        raise ValueError("invalid setting or mode")
    uv_cut, red_cut, forward, reverse, thermal, depth = _SETTINGS[j]

    def simulate(u):
        """Map independent (N,T,2) command paths to voltages and occupancy."""
        x, w = u[..., 0], u[..., 1]
        y = np.stack((
            1.21 + 0.48 * x - 0.29 * w,
            0.94 - 0.34 * x + 0.59 * w,
            0.24 + 0.71 * x + 0.38 * w,
            0.31 - 0.43 * x + 0.76 * w,
            0.13 + 0.57 * x - 0.54 * w,
        ), axis=-1)
        colored = np.zeros_like(x)
        if mode == 0:
            return y, colored
        uv = (np.maximum(np.abs(x) - uv_cut, 0.0) / (1.0 - uv_cut)) ** 2
        red = (np.maximum(np.abs(w) - red_cut, 0.0) / (1.0 - red_cut)) ** 2
        activation = forward * uv
        total = activation + reverse * red + thermal
        progress = -np.expm1(-total)
        created = progress * activation / total
        if mode == 2:
            colored = created
        else:
            colored[:, 0] = created[:, 0]
            for t in range(1, x.shape[1]):
                colored[:, t] = (created[:, t]
                                 + (1.0 - progress[:, t]) * colored[:, t - 1])
        absorbance = depth * colored
        loss = -np.expm1(-absorbance)
        y[..., 0] -= 1.45 * loss
        y[..., 1] += 1.82 * np.expm1(-0.46 * absorbance)
        y[..., 2] += 2.15 * uv * (1.0 - 0.73 * colored)
        y[..., 3] += 2.32 * red * loss
        y[..., 4] += 0.91 * absorbance
        return y, colored

    return simulate
