"""Two-drive cloth handling benches. All states reset at the start of a path."""

import numpy as np


def _read(*channels):
    return np.stack(channels, axis=-1)


def make(g):
    """Construct the five terminal observation maps for one fixture setting."""
    if g not in range(8):
        raise ValueError("fixture index must lie in 0..7")
    hand, trim, bias = (1 if g & (1 << i) else -1 for i in range(3))
    skew = 0.22 * hand
    play = 0.35 + 0.04 * trim
    response = 0.57 + 0.05 * bias

    def platen(u):
        # A rigid carrier follows its drive positions immediately.
        u = np.asarray(u, dtype=float)
        if u.shape[1] == 0:
            return np.zeros((len(u), 5))
        x, y = u[:, -1].T
        x, y = (1 + 0.06 * trim) * x, (1 + 0.06 * bias) * y
        return 1.7 * _read(x, y, 0.8*x + 0.6*y, 0.6*x - 0.8*y, hand*y - 0.2*x)

    def fabric(u):
        # Each opposed tendon pair allows free travel about its last take-up
        # point. A taut side drags that point along the edge of the interval.
        q, s, p, r = np.zeros((4, len(u)))
        for x, y in np.asarray(u, dtype=float).transpose(1, 2, 0):
            a, b = x + skew*y, y - skew*x
            q = np.clip(q, a - play, a + play)
            s = np.clip(s, b - play, b + play)
            # Cloth deformation lags the two hidden take-up points.
            p += response * (q - p)
            r += response * (s - r)
        return p, r, p*r, p*p - r*r

    def face(u):
        p, r, shear, warp = fabric(u)
        return 3.5 * _read(p, r, 0.8*p + 0.6*r + 0.4*shear,
                           1.8*shear - 0.8*r, 0.45*p + 1.45*warp)

    def shuttle(u):
        # Two damped modes of a spring-mounted shuttle.
        m, n, j, k = np.zeros((4, len(u)))
        for x, y in np.asarray(u, dtype=float).transpose(1, 2, 0):
            j = 0.71*j + 0.53*x - (0.72 + 0.08*bias)*m
            k = 0.62*k + 0.53*y - (1.12 + 0.08*trim)*n
            m += j
            n += k
        return 2.1 * _read(m, n, j, k, 0.6*m + 0.8*hand*n)

    def oblique(u):
        p, r, shear, warp = fabric(u)
        return 3.5 * _read(0.6*p - 0.8*r, -0.8*p - 0.6*r,
                           -0.7*p + 0.6*r - 0.65*shear,
                           0.8*p + 0.85*warp, 0.38*r - 2.9*shear)

    def bath(u):
        # Dye and finish deviations about a running bath. Flow washes out
        # dye; uptake of finish depends on local dye and injection rate.
        w, h = np.zeros((2, len(u)))
        for x, y in np.asarray(u, dtype=float).transpose(1, 2, 0):
            w = (0.71 + 0.05*bias - 0.15*y)*w + 0.55*x
            h = (0.63 + 0.05*trim)*h + 0.48*y + 0.26*hand*x*w
        return 2.4 * _read(w, h, 0.6*w - 0.8*h, 0.8*w + 0.6*h, 1.9*w*h)

    return [platen, face, shuttle, oblique, bath]
