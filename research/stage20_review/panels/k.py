"""A pair of coupled electrical transmission lines with dispersive terminations.

A memoryless two-channel transmitter launches travelling voltage waves. Each
line delays and attenuates both directions. Mismatched source impedances and
a coupled, low-pass load send echoes back through the pair. Five filtered
bridge measurements of voltage, normalized current and load charge pass
through soft-limiting sensor amplifiers. All voltages are relative to rest.

The network up to the amplifiers is linear. Its two unit-pulse experiments
give the exact zero-state terminal response for any run of up to 32 ticks.
"""

import numpy as np


_HORIZON = 32


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def _drive(kind, rng):
    axes = _rotation(rng.uniform(-np.pi, np.pi))
    output = _rotation(rng.uniform(-np.pi, np.pi))
    a, b = rng.uniform(0.9, 1.1, 2)
    p, q = rng.choice([-1.0, 1.0], 2)

    def launch(u):
        x, y = np.moveaxis(u @ axes, -1, 0)
        if kind == 0:  # Differential pairs
            v, w = 0.84 * np.tanh(2.1 * a * x), 0.84 * np.tanh(2.1 * b * y)
        elif kind == 1:  # Expansive gain
            v = x * (0.35 + 0.70 * a * x**2)
            w = y * (0.35 + 0.70 * b * y**2)
        elif kind == 2:  # Asymmetric diode curvature
            v = x * (0.72 + p * 0.78 * a * x)
            w = y * (0.72 + q * 0.78 * b * y)
        elif kind == 3:  # Balanced product modulators
            v = 0.70 * x + p * 1.35 * a * x * y
            w = 0.70 * y + q * 0.84 * b * (x**2 - y**2)
        elif kind == 4:  # Amplitude-dependent phase shift
            phase = p * 1.55 * (a * x**2 + b * y**2)
            c, s = np.cos(phase), np.sin(phase)
            v, w = c * x - s * y, s * x + c * y
        else:  # Sinusoidal transfer of a phase-sensitive bridge
            v, w = 0.80 * np.sin(3.55 * a * x), 0.80 * np.sin(3.55 * b * y)
        return np.stack((v, w), axis=-1) @ output

    return launch


def _receiver(delays, rng):
    delays = rng.permutation(delays)
    loss = np.exp(-delays * rng.uniform(0.035, 0.105, 2))
    source_axes = _rotation(rng.uniform(0.0, np.pi))
    load_axes = _rotation(rng.uniform(0.0, np.pi))
    source_r = rng.uniform(0.53, 0.86, 2) * np.array([1.0, -1.0])
    source = (source_axes * source_r) @ source_axes.T
    load_r = rng.uniform(0.56, 0.91, 2) * np.array([-1.0, 1.0])
    pole = rng.uniform(0.28, 0.83, 2)
    fraction = rng.uniform(0.30, 0.76, 2)
    bridge = rng.normal(size=(10, 5))
    sensor_pole = rng.uniform(0.06, 0.55, 5)

    # Axis 1 indexes the two independent unit launches. Incoming waves
    # arrive after the same transit time in either direction. The reflection
    # magnitudes and all filter poles are strictly below one.
    incoming = np.zeros((_HORIZON + max(delays), 2, 2))
    arriving = np.zeros_like(incoming)
    charge = np.zeros((2, 2))
    probe = np.zeros((2, 5))
    kernel = np.empty((_HORIZON, 2, 5))
    for t in range(_HORIZON):
        back = incoming[t]
        forward = back @ source
        if t == 0:
            forward += np.eye(2)
        far = arriving[t]
        modes = far @ load_axes
        charge = pole * charge + (1.0 - pole) * modes
        reflected = (load_r * ((1.0 - fraction) * modes + fraction * charge)) @ load_axes.T
        for j, delay in enumerate(delays):
            arriving[t + delay, :, j] = loss[j] * forward[:, j]
            incoming[t + delay, :, j] = loss[j] * reflected[:, j]

        taps = np.hstack((forward + back, forward - back, far + reflected,
                          far - reflected, charge @ load_axes.T))
        probe = sensor_pole * probe + (1.0 - sensor_pole) * (taps @ bridge)
        kernel[t] = probe

    # Fixed sensitivity calibration for white input, shared across all drives.
    kernel *= rng.uniform(1.00, 1.28, 5) / np.sqrt((kernel**2).sum(axis=(0, 1)))
    limit = rng.uniform(1.35, 2.20, 5)
    return kernel, limit


def _terminal(receiver, drive, mixing=None):
    kernel, limit = receiver

    def terminal(u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 3 or u.shape[2] != 2 or u.shape[1] > _HORIZON:
            raise ValueError("Expected commands of shape (N, T, 2) with 0 <= T <= 32")
        n, steps, _ = u.shape
        if steps == 0:
            return np.zeros((n, 5))
        waves = drive(u)
        if mixing is not None:
            waves = waves @ mixing
        sample = np.einsum("nti,tij->nj", waves, kernel[:steps][::-1])
        return limit * np.tanh(sample / limit)

    return terminal


def make(g):
    """Return A, B, C, D, AB, mixed CD, repeat, partial and novel terminals."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 16:
        raise ValueError("Expected an integer group from 0 to 15")
    seeds = np.random.SeedSequence([0x4B1E2026, int(g)]).spawn(12)
    rng = np.random.default_rng(seeds[0])
    kinds = rng.permutation(6)
    lines = rng.permutation([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4)])
    drives = [_drive(k, np.random.default_rng(s)) for k, s in zip(kinds, seeds[1:7])]
    receivers = [_receiver(d, np.random.default_rng(s)) for d, s in zip(lines, seeds[7:])]
    angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.78, 1.33)
    mixing = _rotation(angle) @ np.array([[1.14, 0.18], [0.0, 0.87]])

    def pair(r, d, mix=None):
        return _terminal(receivers[r], drives[d], mix)

    repeated = int(g) % 4
    originals = tuple(pair(j, j) for j in range(4))
    return originals + (pair(0, 1), pair(2, 3, mixing), pair(repeated, repeated),
                        pair(2, 4), pair(4, 5))
