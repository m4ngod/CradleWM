"""Synthetic ion storage with a surface, a deep reservoir and polarization.

All quantities and time steps are dimensionless. Each call starts at rest.
The two-component variables describe signed deviations from equilibrium.
"""

import numpy as np


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _drive(rng):
    """A memoryless pair of nonlinear interface potentials.

    Oblique axes, asymmetric curvature and a smooth transition in differential
    gain give different command dependences even under linear recombination.
    """
    basis = _rotation(rng.uniform(-np.pi, np.pi))
    basis[:, 1] += rng.uniform(-0.38, 0.38) * basis[:, 0]
    slope = rng.uniform(1.05, 1.95, 2)
    bend = rng.uniform(0.48, 0.88, 2) * rng.choice([-1, 1], 2)
    phase = rng.uniform(2.6, 5.2, 2)
    wave = rng.uniform(0.27, 0.48, 2) * rng.choice([-1, 1], 2)
    skew = rng.uniform(-0.85, 0.85, 2)
    output = _rotation(rng.uniform(-np.pi, np.pi)) * rng.uniform(0.90, 1.12, 2)

    def drive(u):
        x = u @ basis
        z = x[..., ::-1]
        curve = np.tanh(slope * x) + bend * x * z
        return (curve + wave * np.sin(phase * (z + skew * x))) @ output

    return drive


def _receiver(rng):
    """Draw independent uptake, diffusion, leakage and relaxation parameters."""
    entry = _rotation(rng.uniform(-np.pi, np.pi)) * rng.uniform(0.92, 1.45, 2)
    uptake = rng.uniform(0.42, 0.88, 2)
    loss = rng.uniform(0.035, 0.22, 2)
    diffusion = rng.uniform(0.15, 0.43, 2)
    capacity_ratio = rng.uniform(0.55, 1.15, 2)
    drainage = rng.uniform(0.011, 0.094, 2)
    relaxation = rng.uniform(0.19, 0.76, 2)
    screening = rng.uniform(0.24, 0.72, 2)
    coupling = _rotation(rng.uniform(-0.88, 0.88))
    stress = rng.uniform(0.21, 0.77, 2)
    # Mixed probes measure surface potential, stored charge and polarization.
    probes = np.linalg.qr(rng.normal(size=(6, 5)))[0]
    probes *= np.array([1.9, 1.9, 3.8, 3.8, 2.5, 2.5])[:, None]

    def terminal(v):
        surface = np.zeros((v.shape[0], 2))
        bulk = np.zeros_like(surface)
        field = np.zeros_like(surface)
        for potential in (v @ entry).swapaxes(0, 1):
            target = np.tanh(potential - screening * field - stress * bulk)
            rate = uptake / (1.0 + 0.55 * surface**2)
            mobile = (1.0 - rate) * (1.0 - loss) * surface + rate * target
            # Exchange conserves mobile + bulk / capacity_ratio before leakage.
            flux = diffusion * (mobile - bulk)
            surface = mobile - flux
            bulk = (1.0 - drainage) * bulk + capacity_ratio * flux
            equilibrium = np.tanh((1.5 * surface - 0.65 * bulk) @ coupling)
            field = field + relaxation * (equilibrium - field)
        state = np.concatenate((surface, bulk, field), axis=1)
        return state @ probes

    return terminal


def _compose(receiver, drive, mixing=None):
    def run(u):
        v = drive(np.asarray(u, dtype=float))
        return receiver(v if mixing is None else v @ mixing)

    return run


def make(g):
    """Return nine reset-to-terminal functions taking (N, T, 2) to (N, 5).

    Order is A, B, C, D, A fed by B, C fed by mixed D, a repeat, C fed by
    an independent drive, and an independent drive and receiver.
    """
    rng = np.random.default_rng([73190423, int(g)])
    drives = [_drive(rng) for _ in range(6)]
    receivers = [_receiver(rng) for _ in range(5)]
    originals = tuple(_compose(receivers[i], drives[i]) for i in range(4))
    mixing = _rotation(rng.uniform(0.68, 1.33)) @ np.array([[1.17, 0.26], [0.0, 0.85]])
    return originals + (
        _compose(receivers[0], drives[1]),
        _compose(receivers[2], drives[3], mixing),
        originals[g % 4],
        _compose(receivers[2], drives[4]),
        _compose(receivers[4], drives[5]),
    )
