"""Synthetic coherent receivers with paired, lossy optical paths.

Each clock injects two signed fields through a balanced modulator.  In the
first instrument a coupler exchanges a fraction of the two circulating
fields before propagation. A residual thermal gradient changes their optical
lengths in opposite directions. It relaxes towards the intensity imbalance.
Only the optical fields reach the detector, so preheating an empty device is
invisible at reset. A change of round-trip phase models replacing a spacer.

The second instrument combines a short path with a double-pass return and
uses a crossed modulator. The third uses unequal echo delays and a moving
wedge with mechanical play. Each wedge displacement changes the phase of
both echoes. Multiple past inputs can yield the same current displacement,
and phase wraps make the return sensitive to the direction of travel.

Four balanced receivers sample rotated field quadratures. A fifth samples
a superposition of both fields with a weak interference term. Receiver
compression precedes the electronic gain. All quantities are dimensionless.
The coupler is orthogonal and all round-trip magnitudes are below unity.
These are invented discrete models, without calibration to a real device.
"""

import numpy as np


def make(g):
    angle = (g - 3.5) * 0.094
    c, s = np.cos(angle), np.sin(angle)
    mix = 0.24 + 0.022 * g
    cm, sm = np.cos(mix), np.sin(mix)
    phase = 0.73 + 0.048 * g
    preload = 0.8 if g % 2 else -0.8

    def straight(u, v):
        p = u * (1.0 - 0.21 * v * v) + 0.13 * v
        q = v + 0.18 * u * v - 0.14 * u
        return c * p - s * q, s * p + c * q

    def crossed(u, v):
        p = v + 0.36 * u * v + 0.23 * u
        q = -np.sin(1.28 * u) + 0.27 * v * v + 0.11 * v
        return c * p + s * q, c * q - s * p

    def cavity(x, y, heat, shift):
        a = b = np.zeros(x.shape[1], dtype=complex)
        pole_a = 0.875 * np.exp(1j * (phase + shift))
        pole_b = 0.835 * np.exp(1j * (shift - 1.31 + 0.47 * angle))
        for p, q in zip(x, y):
            r = 0.31j * heat
            delay = (1 + r) / (1 - r)
            a, b = (pole_a * delay * (cm * a + sm * b) + p,
                    pole_b * np.conj(delay) * (cm * b - sm * a) + q)
            imbalance = np.abs(a) ** 2 - np.abs(b) ** 2
            heat = 0.948 * heat + 0.052 * np.tanh(imbalance * 0.48)
        return a, b

    def double_pass(x, y, heat, shift):
        a = b = echo = np.zeros(x.shape[1], dtype=complex)
        r = np.exp(1j * (0.83 - angle))
        for p, q in zip(x, y):
            a, b, echo = (0.42j * a + 0.49 * r * echo + (0.74 + 0.6j) * p,
                          0.52 * r * b - 0.4j * a + (0.86 - 0.43j) * q, b)
        return a, b

    def wedge(x, y, heat, shift):
        a = b = a2 = a3 = b2 = np.zeros(x.shape[1], dtype=complex)
        pos = 0.0
        play = 0.4 + 0.08 * angle
        for p, q in zip(x, y):
            target = 0.95 * (p - q) + 0.22 * (a.real + b.imag)
            pos = np.clip(pos, target - play, target + play)
            ret = np.exp(1j * (phase + 3.05 * pos))
            a, b, a2, a3, b2 = (0.24j * a + 0.68 * ret * b2 + p + 0.39j * q,
                                -0.21j * b - 0.72 * ret.conj() * a3 + q - 0.43j * p,
                                a, a2, b)
        return a, b

    def build(drive, propagate, heat=preload, gain=1.0, shift=0.0):
        def run(U):
            u, v = np.asarray(U, dtype=float).T
            x, y = drive(u, v)
            a, b = propagate(x, y, heat, shift)
            i, j = a.real, a.imag
            k, l = b.real, b.imag
            fringe = i - 0.69 * k + 0.36 * j + 0.22 * (i * l - j * k)
            return np.stack((
                3.65 * np.tanh(i + 0.35 * j),
                3.9 * np.tanh(j - 0.35 * i),
                3.65 * np.tanh(k - 0.32 * l),
                3.9 * np.tanh(l + 0.32 * k),
                gain * 2.02 * np.tanh(0.84 * fringe),
            ), axis=1)

        return run

    gain = 2.36
    shift = 0.68
    return [
        build(straight, cavity),
        build(crossed, double_pass),
        build(straight, cavity, heat=-preload),
        build(straight, cavity, gain=gain),
        build(straight, cavity, shift=shift),
        build(straight, cavity, heat=-preload, gain=gain, shift=shift),
        build(straight, wedge),
        build(straight, cavity) if g % 2 == 0 else build(crossed, double_pass),
        build(crossed, cavity),
    ]
