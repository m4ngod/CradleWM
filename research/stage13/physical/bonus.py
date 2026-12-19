"""Two independent mechanical fixtures. Inputs and readouts are in mm."""

import numpy as np


def make(i):
    rng = np.random.default_rng(731405 + int(i))

    # Spring-driven carriage with a frame-mounted viscous damper.
    # One command interval is the unit of time.
    omega = rng.uniform(0.95, 1.38)
    zeta = rng.uniform(0.39, 0.56)
    a = zeta * omega
    b = omega * np.sqrt(1.0 - zeta**2)
    c = np.exp(-a) * np.cos(b)
    s = np.exp(-a) * np.sin(b) / b
    m00, m01 = c + a * s, s
    m10, m11 = -(omega**2) * s, c - a * s

    def carriage(X):
        x = np.asarray(X, dtype=float)
        out = np.empty_like(x)
        y = np.zeros(x.shape[0])
        v = np.zeros_like(y)
        for j, u in enumerate(x.T):
            d = y - u
            y, v = u + m00 * d + m01 * v, m10 * d + m11 * v
            out[:, j] = y
        return out

    # Differential hydraulic actuator with separate forward and return jets.
    gain = rng.uniform(1.08, 1.28)
    forward = rng.uniform(0.61, 0.80)
    reverse = rng.uniform(0.35, 0.52)

    def diaphragm(X):
        x = np.asarray(X, dtype=float)
        out = np.empty_like(x)
        y = np.zeros(x.shape[0])
        for j, u in enumerate(x.T):
            target = gain * u
            error = target - y
            rate = np.where(error >= 0.0, forward, reverse)
            residual = np.maximum(np.sqrt(np.abs(error)) - rate, 0.0)
            y = target - np.sign(error) * residual**2
            out[:, j] = y
        return out

    return carriage, diaphragm
