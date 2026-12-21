"""Four swappable components. Each call starts with an unexcited receiver."""

import numpy as np


def _etalon(rng):
    # Airy transmission, read against its mean over one optical fringe.
    finesse = rng.uniform(5.0, 14.0)
    slope = rng.uniform(2.7, 4.6)
    bias = rng.uniform(0.0, np.pi)
    reference = 1.0 / np.sqrt(1.0 + finesse)

    def transmit(voltage):
        phase = slope * voltage + bias
        return 3.25 * (1.0 / (1.0 + finesse * np.sin(phase)**2) - reference)

    return transmit


def _mixer(rng):
    # Two differential pairs in a Gilbert multiplier, with input offsets.
    a, b = rng.uniform(2.6, 5.0, 2)
    du, dv = rng.uniform(-0.18, 0.18, 2)

    def mix(u, v):
        return 1.4 * np.tanh(a * (u - du)) * np.tanh(b * (v - dv))

    return mix


def _relief(rng):
    # Opposed poppets. Lift grows above cracking pressure. Jet speed grows
    # with the square root of the magnitude of the pressure difference.
    positive, negative = rng.uniform(0.24, 0.46, 2)
    reverse_area = rng.uniform(0.45, 0.85)

    def flow(pressure):
        lift = np.maximum(pressure - positive, 0.0)
        lift -= reverse_area * np.maximum(-pressure - negative, 0.0)
        return 3.5 * lift * np.sqrt(np.abs(pressure))

    return flow


def _annulus(rng):
    # A small photodiode samples a first-order optical vortex. The scanner
    # axes have unequal gains. A reference diode subtracts a fixed pedestal.
    rx, ry = rng.uniform(0.36, 0.61, 2)
    cx, cy = rng.uniform(-0.23, 0.23, 2)

    def intensity(x, y):
        r2 = ((x - cx) / rx)**2 + ((y - cy) / ry)**2
        return 2.95 * (r2 * np.exp(1.0 - r2) - 0.45)

    return intensity


def _receiver(rng, component, wiring, dimension, target):
    # One real pole, one pair of damped quadratures, or both in parallel.
    # The ring-down phase and time constants change with the receiver.
    decay = rng.uniform(0.76, 0.91)
    angle = rng.uniform(1.07, 1.55) if target else rng.uniform(0.43, 0.82)
    pole = rng.uniform(0.49, 0.73) if target else rng.uniform(0.77, 0.9)
    if dimension == 1:
        transition = np.array([[pole]])
        drive = np.array([np.sqrt(1.0 - pole**2)])
        probes = np.ones((1, 5))
    else:
        c, s = decay * np.cos(angle), decay * np.sin(angle)
        transition = np.zeros((dimension, dimension))
        transition[:2, :2] = [[c, -s], [s, c]]
        drive = np.zeros(dimension)
        drive[0] = np.sqrt(2.0 * (1.0 - decay**2))
        azimuth = rng.permutation(5) * (2.0 * np.pi / 5) + rng.uniform(0, 2*np.pi)
        probes = np.vstack((np.cos(azimuth), np.sin(azimuth)))
        if dimension == 3:
            transition[2, 2] = pole
            drive[2] = np.sqrt(1.0 - pole**2)
            probes = np.vstack((np.sqrt(2.0) * probes, np.ones(5))) / np.sqrt(3.0)

    probes *= rng.choice([-1.0, 1.0], 5) * rng.uniform(1.3, 1.8, 5)
    offset = rng.uniform(-0.55, 0.55, 5)

    def read(controls):
        u = np.asarray(controls, dtype=float)
        if u.ndim != 3 or u.shape[2] != 2:
            raise ValueError("expected controls of shape (N, T, 2)")
        n, steps, _ = u.shape
        if steps == 0:
            return np.broadcast_to(offset, (n, 5)).copy()
        signal = component(*(w[0] * u[..., 0] + w[1] * u[..., 1] for w in wiring))
        # Unroll the exact recurrence x[t+1] = transition @ x[t] + drive * signal[t].
        weights = np.empty((steps, dimension))
        weights[-1] = drive
        for i in range(steps - 2, -1, -1):
            weights[i] = transition @ weights[i + 1]
        return (signal @ weights) @ probes + offset

    return read


def make(g):
    """Return (label, source, target) triples for one of sixteen variants."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 16:
        raise ValueError("g must be an integer from 0 to 15")
    cases = []
    for i, (label, build, sd, td) in enumerate((
        ("Etalon", _etalon, 1, 2),
        ("Mixer", _mixer, 2, 3),
        ("Relief", _relief, 3, 2),
        ("Annulus", _annulus, 2, 1),
    )):
        rng = np.random.default_rng([890373, int(g), i])
        component = build(rng)
        if build in (_etalon, _relief):
            theta = rng.uniform(-np.pi, np.pi)
            phi = theta + rng.uniform(0.67, 1.55)
            first = np.array([[np.cos(theta), np.sin(theta)]])
            second = np.array([[np.cos(phi), np.sin(phi)]])
        else:
            first = np.eye(2) * rng.choice([-1.0, 1.0], 2)
            second = first[::-1] * np.array([[1.0], [-1.0]])
        src = _receiver(rng, component, first, sd, False)
        dst = _receiver(rng, component, second, td, True)
        cases.append((label, src, dst))
    return cases
