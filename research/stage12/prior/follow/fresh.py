"""Independent clean synthetic responses. Only make(g) is required by the harness."""

import operator
import numpy as np

__all__ = ["make"]


def _spring(a, b, ratio, gap, gain):
    def extension(x):
        return x[:, -1, a] - ratio * x[:, -1, b]

    def source(x):
        return 3.35 * gain * extension(x)

    def target(x):
        u = extension(x)
        return 5.4 * gain * np.sign(u) * np.maximum(np.abs(u) - gap, 0.0)

    return source, target


def _damper(a, retention, gain):
    def displacement(x):
        u = np.zeros(len(x))
        for t in range(8):
            u = retention * u + (1 - retention) * x[:, t, a]
        return u

    def source(x):
        return 3.25 * gain * np.tanh(3.0 * displacement(x))

    def target(x):
        return 6.6 * gain * displacement(x)

    return source, target


def _slider(a, b, span, gain):
    def arms(x):
        position = span * np.abs(x[:, -1, b])
        return x[:, -1, a], position

    def source(x):
        force, position = arms(x)
        return 7.2 * gain * force * (1.0 - position)

    def target(x):
        force, position = arms(x)
        return 8.9 * gain * force * position

    return source, target


def _backlash(a, width, gain):
    def follower(x):
        u = np.zeros(len(x))
        for t in range(8):
            drive = x[:, t, a]
            u = np.clip(u, drive - width, drive + width)
        return u

    def source(x):
        return 7.4 * gain * follower(x)

    def target(x):
        return 7.2 * gain * (x[:, -1, a] - follower(x))

    return source, target


def _exchange(a, b, delay, weight, gain):
    def paths(x):
        forward = x[:, -1, a] * x[:, -1-delay, b]
        reverse = weight * x[:, -1, b] * x[:, -1-delay, a]
        return forward, reverse

    def source(x):
        forward, reverse = paths(x)
        return 6.15 * gain * (forward + reverse)

    def target(x):
        forward, reverse = paths(x)
        return 6.15 * gain * (forward - reverse)

    return source, target


def _valve(a, b, sensitivity, gain):
    def balance(x):
        stored = np.zeros(len(x))
        for t in range(8):
            aperture = 0.5 * (1.0 + sensitivity * x[:, t, b])
            flow = aperture * (x[:, t, a] - stored)
            stored = stored + flow
        return stored, flow

    def source(x):
        return 6.65 * gain * balance(x)[0]

    def target(x):
        return 6.3 * gain * balance(x)[1]

    return source, target


def _zero(x):
    return np.zeros(len(x))


def _latched(a, gain):
    # The delayed latch cannot act until the ninth sample. See README.md.
    def source(x):
        return 4.0 * gain * x[:, -1, a]

    def target(x):
        return 5.3 * gain * np.clip(x[:, -1, a], -0.56, 0.56)

    return source, target


def make(g):
    """Generate the eight pairs for one group. All randomness ends here."""
    g = operator.index(g)
    if not 16 <= g < 48:
        raise ValueError("group outside 16..47")
    rng = np.random.default_rng([0x7116EEA3, g])

    def axes():
        return tuple(map(int, rng.permutation(3)[:2]))

    def gain():
        return rng.uniform(0.93, 1.07)

    return [
        ("spring", "familiar", *_spring(*axes(), rng.uniform(0.55, 0.93),
                                         rng.uniform(0.25, 0.39), gain())),
        ("damper", "familiar", *_damper(axes()[0], rng.uniform(0.32, 0.56), gain())),
        ("slider", "recombine", *_slider(*axes(), rng.uniform(0.76, 0.98), gain())),
        ("backlash", "recombine", *_backlash(axes()[0], rng.uniform(0.33, 0.48), gain())),
        ("exchange", "joint", *_exchange(*axes(), int(rng.integers(1, 3)),
                                          rng.uniform(0.52, 0.84), gain())),
        ("valve", "joint", *_valve(*axes(), rng.uniform(0.70, 0.98), gain())),
        ("null", "null", _zero, _zero),
        ("latched", "hidden", *_latched(axes()[0], gain())),
    ]
