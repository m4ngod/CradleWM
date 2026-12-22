"""Five pressure taps on a duct with a threshold-coupled side cavity.

The two signed commands drive a uniform pressure and the first longitudinal
cosine profile. Their direct fields settle within each sample. Opposed
preloaded reeds pass the signed excess pressure at a side tap to a slower
acoustic resonator. Its reradiated field uses the second cosine profile.
The approximation neglects loading of the direct fields by the side branch.

The latent trace is the signed pressure amplitude of the reradiated mode.
Mode 0 seals the branch. Mode 1 retains acoustic inertia and compliance.
Mode 2 uses the same branch's equilibrium pressure at every sample.
"""

import numpy as np


# Tap position / duct length, cracking pressure, branch gain, natural
# frequency in radians per sample, and damping ratio, all in reduced units.
_SETTINGS = (
    (0.07, 0.32, 0.85, 1.03, 0.36),
    (0.58, 0.44, 0.75, 0.83, 0.42),
    (0.88, 0.36, 1.05, 1.32, 0.38),
    (0.37, 0.51, 0.68, 0.74, 0.32),
    (0.97, 0.30, 1.24, 1.16, 0.29),
    (0.13, 0.47, 0.62, 1.41, 0.46),
    (0.46, 0.39, 1.13, 0.92, 0.34),
    (0.66, 0.33, 0.93, 1.25, 0.40),
)


def make(j, mode):
    """Build a reset-on-call simulator for commands shaped (paths, time, 2)."""
    if j not in range(8) or mode not in (0, 1, 2):
        raise ValueError("Expected setting 0..7 and mode 0..2")
    port, threshold, gain, omega, damping = _SETTINGS[j]
    x = np.array([0.035, 0.21, 0.48, 0.72, 0.935])
    direct = np.array([1.24, 1.78 * np.cos(np.pi * port)])
    first = 1.78 * np.cos(np.pi * x)
    second = np.cos(2 * np.pi * port) * np.cos(2 * np.pi * x)

    # Exact held-input transition for q'' + 2*damping*q' + q = force
    # in natural time omega*t. Velocity is measured in the same time units.
    beta = np.sqrt(1.0 - damping**2)
    decay = np.exp(-omega * damping)
    c = decay * np.cos(omega * beta)
    s = decay * np.sin(omega * beta) / beta
    a, d = c + damping * s, c - damping * s

    def simulate(u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 3 or u.shape[-1] != 2:
            raise ValueError("Commands must have shape (paths, time, 2)")
        y = direct[0] * u[..., :1] + first * u[..., 1:]
        q = np.zeros(u.shape[:2])
        if mode == 0:
            return y, q

        # Normalize by the maximum attainable pressure at this tap.
        p = (direct[0] * u[..., 0] + direct[1] * u[..., 1]) / np.abs(direct).sum()
        force = gain * np.sign(p) * np.maximum(np.abs(p) - threshold, 0.0)
        if mode == 2:
            q = force
        else:
            pressure = np.zeros(len(u))
            velocity = np.zeros(len(u))
            for t in range(u.shape[1]):
                offset = pressure - force[:, t]
                pressure = force[:, t] + a * offset + s * velocity
                velocity = d * velocity - s * offset
                q[:, t] = pressure
        return y + second * q[..., None], q

    return simulate
