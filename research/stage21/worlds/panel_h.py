"""Five resettable, dimensionless devices with terminal analog gauges.

Each callable accepts (batch, steps, 2) signed drives and returns (batch, 5).
One step holds the drives fixed. Gauges are tared at zero drive from rest.
All parameters stay fixed across calls, with separate random streams by device.
"""

import numpy as np


def _soft(x):
    """Smooth, odd saturation with unit slope at the origin."""
    return x / np.sqrt(1.0 + x * x)


def _channels(*signals):
    return np.stack(signals, axis=1)


def _rotate(x, y, t):
    """Rotate by twice arctan(t), using a unit-length complex multiplier."""
    c = (1.0 - t * t) / (1.0 + t * t)
    s = 2.0 * t / (1.0 + t * t)
    return c * x - s * y, s * x + c * y


def make(g):
    """Return A, C, D, R, N for one of eight reproducible builds."""
    streams = np.random.SeedSequence([215047, int(g)]).spawn(4)

    def tune(index, *nominal):
        rng = np.random.default_rng(streams[index])
        return np.asarray(nominal) * rng.uniform(0.94, 1.06, len(nominal))

    ax, ay = tune(0, 0.46, 0.61)
    hx, hy, kx, ky, xx, xy, yx, yy, skew = tune(
        1, 0.37, 0.30, 1.82, 1.94, 1.27, 1.09, 1.31, 1.20, 0.67
    )
    decay, twist, drive = tune(2, 0.81, 0.45, 0.84)
    joint1, joint2, length = tune(3, 0.43, 0.61, 0.81)

    def A(u):
        """Independent pump lags with a fixed linear network of pressure taps."""
        x = y = np.zeros(len(u))
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            x = x + ax * (a - x)
            y = y + ay * (b - y)
        return _channels(2 * x + y, x - 2 * y, 1.8 * (x + y),
                         2.5 * x - 0.7 * y, -0.8 * x - 2.2 * y)

    def manifold(u):
        """Four outlet flows immediately before the final pilot recharge.

        A constant unit supply feeds a left/right jet splitter and then two
        upper/lower splitters. Each fraction has a small bypass to prevent
        complete closure. The secondary jets share a pilot but their drive
        ports are oppositely canted, so a differential trim steers them apart.

        x and y are signed pressure differences in two compliant pilot lines.
        The receiver imbalances recharge both lines simultaneously at the end
        of each hold. Same-axis feedback favors the occupied outlet while the
        crossed pilot hoses have opposite polarity. Pilot sensing draws
        negligible flow. Each update is a convex average of bounded signals.
        """
        x = y = np.zeros(len(u))
        lu = ld = ru = rd = np.full(len(u), 0.25)
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            side = kx * (0.76 * a + xx * x - xy * y + 0.35 * b * y)
            lift = ky * (0.72 * b + yy * y + yx * x - 0.34 * a * x)
            trim = skew * _soft(1.4 * a - b + 1.6 * x * y)
            left = 0.5 + 0.46 * _soft(side)
            lu = left * (0.5 + 0.46 * _soft(lift + trim))
            ru = (1.0 - left) * (0.5 + 0.46 * _soft(lift - trim))
            ld, rd = left - lu, (1.0 - left) - ru
            x = x + hx * (2.0 * left - 1.0 - x)
            y = y + hy * (2.0 * (lu + ru) - 1.0 - y)
        return lu, ld, ru, rd

    def C(u):
        """Opposing flowmeters and differential jet impact forces."""
        p, q, r, s = manifold(u)
        return _channels(2.7 * (p - s), 2.7 * (q - r),
                         1.65 * (p + q - r - s),
                         2.6 * (p*p + r*r - q*q - s*s),
                         3.4 * (p*p + s*s - q*q - r*r))

    def D(u):
        """A damped circular vibration sampled by five angled pickups."""
        x = y = np.zeros(len(u))
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            x, y = _rotate(decay * x, decay * y, twist)
            x, y = x + drive * a, y + drive * b
        return _channels(x + 0.7 * y, y - 0.85 * x, -1.1 * x - 0.4 * y,
                         1.2 * y - 0.35 * x, 0.5 * x - 1.1 * y)

    def R(u):
        """Re-plumb the same outlets to pooled and biased orifice gauges.

        A small reference bleed regularizes the square-root response. The
        last channel compares two opposed taps with compressive gain.
        """
        p, q, r, s = manifold(u)
        return _channels(1.95 * ((q + s)**2 - (p + r)**2),
                         3.8 * (np.sqrt(p + s + 0.04) - np.sqrt(q + r + 0.04)),
                         3.4 * (np.sqrt(s + 0.04) - np.sqrt(q + 0.04)),
                         2.4 * (p*p + q*q - r*r - s*s),
                         1.7 * _soft(3.5 * (r - p)))

    def N(u):
        """Two hinged links viewed by five range sensors above the tip plane.

        Drives set relative joint increments. The second link begins at a
        right angle to the first. The nonzero sensor height smooths ranges
        even when the tip passes directly underneath a sensor.
        """
        x = w = np.ones(len(u))
        y = z = np.zeros(len(u))
        for a, b in np.asarray(u, dtype=float).transpose(1, 2, 0):
            x, y = _rotate(x, y, joint1 * a)
            z, w = _rotate(z, w, joint2 * b)
        tx = x + length * (x * z - y * w)
        ty = y + length * (x * w + y * z)

        def distance(i, j):
            rest = np.sqrt((1.0 - i)**2 + (length - j)**2 + 0.25)
            return 1.45 * (np.sqrt((tx - i)**2 + (ty - j)**2 + 0.25) - rest)

        return _channels(distance(1.6, 0.4), distance(-1.3, 0.2),
                         distance(0.1, -1.7), distance(-0.7, 1.4),
                         distance(1.1, -1.2))

    return A, C, D, R, N
