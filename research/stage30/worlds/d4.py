"""Two-coil magnetic specimen with two populations of pinned domain walls.

Both commands are coil currents in units of 1 A. The longitudinal field h
is in units of 1 kA/m at joint full drive. A reversible susceptibility gives
an affine background. Each population has a pinning field r. Its wall
coordinate stays fixed until h lies more than r away, then follows h at
that separation. The specimen starts demagnetized on every path. Samples
are quasistatic, with negligible creep between readings.

Mode 0 senses only the background. Mode 2 uses the virgin curve at each
sample. Mode 1 retains both wall coordinates. The hidden trace contains
these coordinates in field units. Five field probes report volts, with
different direct coil pickup and coupling to the saturating wall moment.
"""

import numpy as np


# Secondary coil strength, soft and hard pinning fields, soft fraction,
# inverse moment saturation scale, and relative probe gain.
_SPECIMENS = (
    (0.34, 0.258, 0.481, 0.63, 3.45, 1.03),
    (0.53, 0.271, 0.454, 0.56, 3.85, 1.10),
    (0.24, 0.307, 0.522, 0.72, 4.15, 0.95),
    (0.62, 0.243, 0.417, 0.49, 3.65, 1.18),
    (0.40, 0.285, 0.540, 0.68, 3.25, 1.14),
    (0.28, 0.251, 0.462, 0.53, 4.30, 0.90),
    (0.57, 0.296, 0.501, 0.74, 3.95, 1.05),
    (0.19, 0.318, 0.555, 0.59, 3.70, 1.16),
    (0.44, 0.264, 0.432, 0.61, 4.40, 0.97),
    (0.31, 0.292, 0.495, 0.46, 3.55, 1.12),
    (0.48, 0.247, 0.515, 0.70, 3.15, 1.08),
    (0.37, 0.279, 0.448, 0.54, 4.05, 1.01),
)


def make(j, mode):
    """Return a resettable batch simulator for specimen j and mode 0, 1 or 2."""
    if not 0 <= j < len(_SPECIMENS) or mode not in (0, 1, 2):
        raise ValueError("Expected specimen 0..11 and mode 0, 1 or 2")
    coil, soft, hard, weight, slope, gain = _SPECIMENS[j]
    radii = np.array((soft, hard))

    def simulate(u):
        u = np.asarray(u, dtype=np.float64)
        a, b = u[..., 0], u[..., 1]
        h = (a + coil * b) / (1.0 + coil)
        z = np.zeros(h.shape + (2,), dtype=np.float64)
        if mode == 1:
            wall = np.zeros((h.shape[0], 2), dtype=np.float64)
            for t in range(h.shape[1]):
                field = h[:, t, None]
                wall = np.clip(wall, field - radii, field + radii)
                z[:, t] = wall
        elif mode == 2:
            field = h[..., None]
            z = np.clip(0.0, field - radii, field + radii)
        m = gain * (weight * np.tanh(slope * z[..., 0])
                    + (1.0 - weight) * np.tanh(slope * z[..., 1]))
        y = np.stack((
            0.09 + 1.12 * h + 1.16 * m,
            -0.16 + 0.76 * b - 0.54 * a - 0.83 * m,
            0.32 + 0.91 * a + 0.22 * b + 0.68 * m,
            0.04 - 0.31 * a - 0.82 * b + 1.04 * m,
            -0.25 + 0.45 * a - 0.71 * b + 0.92 * m,
        ), axis=-1)
        return y, z

    return simulate
