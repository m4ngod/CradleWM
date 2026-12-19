"""Two independent readouts of an eight-step calibration record."""

import numpy as np

__all__ = ["make"]


def _read(source, dials):
    n, steps, _ = dials.shape
    probes = np.zeros((n * steps, 8, 3), dtype=np.float64)
    probes[:, -1, :2] = dials.reshape(-1, 2)
    return np.asarray(source(probes), dtype=np.float64).reshape(n, steps)


def _mount(source, pulse, trim, lever, gear):
    def travel(x):
        x = np.asarray(x, dtype=np.float64)
        rate = _read(source, x[:, :, :2])
        duration = pulse * (1.0 + trim * x[:, :, 2])
        return np.sum(rate * duration, axis=1)

    def midpoint(x):
        x = np.asarray(x, dtype=np.float64)
        stroke = _read(source, x[:, :, 1:]) * (1.0 + lever * x[:, :, 0])
        high = np.max(stroke, axis=1, initial=0.0)
        low = np.min(stroke, axis=1, initial=0.0)
        return (gear * 0.5) * (high + low)

    return travel, midpoint


def make(g, devices):
    """Replace the two readouts, preserving calibration and independent response."""
    rng = np.random.default_rng(431925 + int(g))
    base = rng.uniform(0.31, 0.36)
    slope = rng.uniform(0.24, 0.50)
    pulse = base * (1.0 + slope * np.linspace(-1.0, 1.0, 8))
    trim = rng.uniform(0.28, 0.57)
    lever = rng.uniform(0.32, 0.53)
    gear = rng.uniform(1.83, 2.14)
    return [
        (source, *_mount(source, pulse, trim, lever, gear), independent)
        for source, _, _, independent in devices
    ]
