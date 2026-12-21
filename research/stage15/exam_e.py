"""Four paired, deterministic, dimensionless physical simulations."""

from operator import index

import numpy as np


def _instrument(rng, step, initial, gain):
    """Five oblique probes with equal sensitivity to each state direction."""
    d = len(initial)
    theta = 2 * np.pi * np.arange(5) / 5
    frame = np.column_stack((np.cos(theta), np.sin(theta), np.full(5, 2**-0.5)))
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    probes = gain * np.sqrt(2 / d) * (frame[:, :d] @ rotation)
    bias = rng.uniform(-1.2, 1.2, 5)

    def read(controls):
        u = np.asarray(controls, dtype=float)
        if u.ndim != 3 or u.shape[-1] != 2:
            raise ValueError("controls must have shape (N, T, 2)")
        state = tuple(np.full(len(u), x, dtype=float) for x in initial)
        for a, b in u.transpose(1, 2, 0):
            state = step(*state, a, b)
        return np.column_stack(state) @ probes.T + bias

    return read


def _foil(rng):
    # Incidence and fan speed set lift and drag. Beyond stall lift drops
    # even as drag rises. Loads are relative to the test stand's tare.
    span = rng.uniform(1.65, 2.05)
    stall = rng.uniform(1.03, 1.33)
    fan = rng.uniform(0.43, 0.62)

    def loads(a, b):
        angle = span * a
        pressure = (1 + fan * b) ** 2
        lift = 2.1 * pressure * np.sin(angle) / (1 + (angle / stall) ** 4)
        drag = pressure * (0.18 + np.sin(0.78 * angle) ** 2) - 0.72
        return lift, drag

    def balance(x, y, a, b):
        lift, drag = loads(a, b)
        return 0.62*x + 0.35*y + 0.48*lift, -0.35*x + 0.62*y + 0.55*drag

    def carriage(x, y, z, a, b):
        lift, drag = loads(a, b)
        return (0.38*x - 0.20*y + 0.68*drag - 0.17*lift,
                0.32*np.tanh(x) + 0.67*y - 0.18*z + 0.42*lift,
                0.43*y + 0.51*z - 0.25*drag)

    return ("foil", _instrument(rng, balance, (0.1, -0.2), 3.0),
            _instrument(rng, carriage, (-0.2, 0.05, 0.3), 3.3))


def _heater(rng):
    # Two voltage rails feed one resistive film with power limiting.
    # Temperature and power are measured relative to a nominal load.
    ratio = rng.uniform(0.79, 1.19)
    trim = rng.uniform(-0.23, 0.23)
    limit = rng.uniform(1.15, 1.45)

    def power(a, b):
        square = (a - ratio*b + trim) ** 2
        return 3.75 * (square / (1 + limit*square) - 0.26)

    def plate(x, y, a, b):
        p = power(a, b)
        return 0.47*x + 0.07*y + 0.81*p, 0.41*x + 0.51*y

    def jacket(x, y, z, a, b):
        p = power(a, b)
        return (0.51*x + 0.33*y + 0.17*p,
                0.16*x + 0.32*y + 0.14*z + 0.67*p,
                0.24*y + 0.58*z - 0.08*z*np.abs(z))

    return ("heater", _instrument(rng, plate, (-0.1, 0.25), 2.9),
            _instrument(rng, jacket, (0.1, 0.2, 0.0), 3.9))


def _linkage(rng):
    # Endpoint of a two-link arm driven by base and relative joint angles.
    radius = rng.uniform(0.59, 0.91)
    mount = rng.uniform(0.59, 1.26)
    travel = rng.uniform(1.31, 1.76)

    def tip(a, b):
        base = travel * a
        end = base + mount + 1.74*b
        return (np.cos(base) + radius*np.cos(end) - 0.75,
                np.sin(base) + radius*np.sin(end) - 0.28)

    def sled(x, y, a, b):
        h, v = tip(a, b)
        return 0.68*x + 0.67*h, 0.19*x + 0.37*y + 0.62*v

    def gimbal(x, y, a, b):
        h, v = tip(a, b)
        return (0.52*x - 0.47*y + 0.48*v + 0.26*h,
                0.47*x + 0.52*y - 0.61*h + 0.14*v)

    return ("linkage", _instrument(rng, sled, (0.19, -0.1), 2.8),
            _instrument(rng, gimbal, (-0.16, 0.2), 3.0))


def _snap(rng):
    # Compressive preload controls the barrier between the two stable
    # deflections of a buckled strip. Transverse force selects a branch.
    buckle = rng.uniform(1.34, 1.60)
    preload = rng.uniform(0.65, 0.93)
    force = rng.uniform(2.13, 2.63)

    def deflect(s, a, b):
        return np.tanh((buckle + preload*b)*s + force*a)

    def pad(s, x, a, b):
        new = deflect(s, a, b)
        return new, 0.57*x + 0.49*new

    def reed(s, x, y, a, b):
        new = deflect(s, a, b)
        return (new, 0.68*x - 0.41*y + 0.23*new,
                0.41*x + 0.68*y + 0.62*(new - s))

    return ("snap", _instrument(rng, pad, (-0.75, -0.5), 2.3),
            _instrument(rng, reed, (-0.75, 0.1, 0.0), 2.8))


def make(g):
    """Return (name, source, target) triples for variant 0 through 15."""
    g = index(g)
    if not 0 <= g < 16:
        raise ValueError("variant must lie in [0, 15]")
    rng = np.random.default_rng([15105, g])
    return [build(rng) for build in (_foil, _heater, _linkage, _snap)]
