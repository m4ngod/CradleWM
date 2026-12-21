"""Synthetic pulsed optics, in normalized units and one update per pulse.

Inputs are signed field quadratures relative to a coherent bias. Each call
starts with empty delay lines and vanishing deviations from the bias point.
Only the terminal voltages from five balanced receivers are observable.
The maps approximate mode competition, storage and loss phenomenologically.
They are not a fit to any particular material.
"""

import numpy as np


def _reset(u):
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 3 or u.shape[2] != 2:
        raise ValueError("expected (batch, pulses, 2)")
    return u.transpose(1, 2, 0), np.zeros(u.shape[0])


def _receiver(rng, reverse=False):
    # Two interference terms per port, with the zero-drive voltage removed.
    # Each term responds to several fields. No port monitors a single mode.
    weights = np.array([
        [1.18, -0.70, 0.83, 1.07, -0.56],
        [0.65, 1.14, -1.02, 0.58, 1.03],
        [0.88, 0.67, 0.57, -0.90, -1.18],
        [-0.77, 1.06, 0.81, -0.60, 0.87],
        [1.03, -0.86, -0.63, -1.13, 0.72],
    ]) * rng.uniform(0.94, 1.06, (5, 5))
    a, b, c, d, e = weights
    phi, psi = rng.uniform(-0.42, 0.42, (2, 5))

    def measure(p, q, r, s, t):
        if reverse:
            # Exchange the signal and reference paths, change their phase
            # plates and insert a weak intensity-dependent phase shifter.
            p, q, r, s, t = -s, r, -p + 0.47 * q * s, -t, q + 0.38 * p * r
        p, q, r, s, t = (v[:, None] for v in (p, q, r, s, t))
        left = a * p + b * q + c * r + d * s + e * t
        right = c * p - e * q + d * r - a * s + b * t
        return (1.28 * (np.sin(phi + left) - np.sin(phi))
                + 0.69 * (np.sin(psi + right) - np.sin(psi)))

    return measure


def make(g):
    """Return the A, C, D, R, N terminal maps for realization g in 0..7."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 8:
        raise ValueError("g must be an integer in 0..7")
    streams = np.random.SeedSequence([21005, int(g)]).spawn(9)
    ra, rc, rd, rn, *ports = [np.random.default_rng(seed) for seed in streams]
    a_read, c_read, d_read, r_read, n_read = [
        _receiver(rng, reverse=i == 3) for i, rng in enumerate(ports)
    ]
    ax, ay, az = ra.uniform([0.30, 0.40, 0.52], [0.38, 0.50, 0.62])
    feedback, drive, tap, damping = rc.uniform(
        [1.62, 1.34, 1.10, 0.16], [1.76, 1.48, 1.24, 0.22])
    decay, twist = rd.uniform([0.70, 1.08], [0.76, 1.20])
    recovery, depletion = rn.uniform([0.79, 0.64], [0.85, 0.76])

    def A(u):
        # Weakly dispersive passive filter with three short relaxation times.
        pulses, zero = _reset(u)
        p = q = r = s = t = zero
        for x, y in pulses:
            r = az * r + (1 - az) * (p - q)
            s, t = 0.42 * p + 0.27 * y, 0.57 * q - 0.25 * x
            p, q = ax * p + (1 - ax) * x, ay * q + (1 - ay) * y
        return a_read(p, q, r, s, t)

    def switch(u):
        # Saturating positive feedback supports two polarization branches.
        # The differential field returns after two pulses and interferes
        # with the new drive. Slow heating opposes sustained polarization.
        pulses, zero = _reset(u)
        m = hot = lag = echo = p = q = h = zero
        for x, y in pulses:
            kick = drive * (x - 0.53 * y) + tap * echo + 0.91 * y * lag
            target = np.tanh(feedback * m + kick - 0.64 * hot)
            m = damping * m + (1 - damping) * target
            hot = 0.88 * hot + 0.12 * m
            angle = 0.97 * m + 0.38 * h
            cs, sn = np.cos(angle), np.sin(angle)
            p = 0.43 * p + 0.68 * (cs * x - sn * y)
            q = 0.59 * q + 0.59 * (sn * x + cs * y)
            h = 0.63 * h + 0.37 * (p * q + m * echo)
            echo, lag = lag, y + 0.41 * x
        # The stored polarization changes the outgoing fields through
        # rotation and interference with a biased reference arm.
        return (p, q, 0.65 * m * (1 + 0.31 * p) + 0.33 * h,
                0.62 * echo - 0.42 * hot, 0.52 * h + 0.54 * q * m + 0.25 * lag)

    def C(u):
        return c_read(*switch(u))

    def D(u):
        # Lossy ring with a rotating mode and a second detuned mode.
        pulses, zero = _reset(u)
        p = q = r = s = t = zero
        for x, y in pulses:
            angle = twist + 0.54 * x * y
            cs, sn = np.cos(angle), np.sin(angle)
            r, s = 0.55 * s + 0.46 * p, -0.55 * r + 0.46 * q
            t = 0.51 * t + 0.50 * (x * q - y * p)
            p, q = (decay * (cs * p - sn * q) + 0.63 * x,
                    decay * (sn * p + cs * q) + 0.63 * y)
        return d_read(p, q, r, s, t)

    def R(u):
        return r_read(*switch(u))

    def N(u):
        # Shared saturable gain, depleted by fluence and replenished
        # between pulses. The two paths have unequal absorption.
        pulses, zero = _reset(u)
        loss = p = q = r = s = t = zero
        for x, y in pulses:
            fluence = x * x + 0.74 * y * y
            gain = 1.0 - recovery * loss
            loss = 1.0 - gain * np.exp(-depletion * fluence)
            r = 0.68 * r + 0.48 * (p * p - q * q)
            s, t = 0.57 * s + 0.44 * q, 0.47 * t + 0.57 * p
            p = 0.38 * p + (0.32 + 1.15 * gain) * x
            q = 0.29 * q + (0.48 + 0.78 * gain) * y
        return n_read(p, q, r, s, t)

    return A, C, D, R, N
