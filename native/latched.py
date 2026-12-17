# Matched-history simulation with a latched brake.
import numpy as np
FAMILIES = ('power brake', 'zone brake', 'twin reservoir', 'rectifier', 'phase clutch', 'thermal stripe')
RANGES = (((0.22, 0.76), (0.24, 0.47), (0.52, 1.47)), ((0.22, 0.6), (0.16, 0.4), (0.51, 1.5)), ((0.04, 0.12), (0.14, 0.31), (0.92, 1.55)), ((0.09, 0.32), (2.0, 6.0), (0.91, 1.65)), ((0.43, 1.03), (0.074, 0.165), (0.82, 1.55)), ((0.13, 0.385), (0.026, 0.066), (0.8, 1.55)))


# The preparatory stroke sets a brake. Its setting latches for the coast.
# These are discrete 50 Hz updates. Coast is integrated analytically.
# Two serial stores. A changes rapidly, B records the trailing signal from A.
# Saturated rectification of acceleration plus rate-dependent cooling.
# Rotating clutch advances most strongly when driven close to its resonant speed.
# A heating track is active only within a finite zone. Assume no cooling
# between preparation and release. Dissipation per unit time scales as v^2.
def new_solve(k, v, param):
    p, q, r = param.T[:, :, None]
    s = (v[..., 1:] + v[..., :-1]) * 0.5
    h = 0.02
    speed = v[..., -1]
    x = h * np.sum(s, axis=-1)
    if k == 0:
        z = 1 - np.exp(-((speed + 0.12 * p) / q) ** 1.5)
    elif k == 1:
        z = (1 + np.tanh((x - p) / q)) * 0.5
    elif k == 2:
        a = np.zeros_like(x)
        b = np.zeros_like(x)
        alpha = -np.expm1(-h / p)
        beta = -np.expm1(-h / q)
        for u in s.transpose(2, 0, 1):
            b += beta * (a - b)
            a += alpha * (u - a)
        z = 0.5 + 0.5 * np.tanh((b - 0.57) / 0.26)
    elif k == 3:
        acc = np.abs(np.diff(v, axis=-1)) / h
        z = np.zeros_like(x)
        for u in acc.transpose(2, 0, 1):
            a = u / (u + q)
            z += -np.expm1(-h * (1 + 0.7 * a) / p) * (a - z)
        z = 0.5 + 0.5 * np.tanh((z - 0.48) / 0.23)
    elif k == 4:
        dwell = h * np.sum(np.exp(-0.5 * ((s - p[..., None]) / q[..., None]) ** 2), axis=-1)
        z = 0.5 + 0.5 * np.cos(17.0 * dwell + 0.33)
    elif k == 5:
        mid = h * (s.cumsum(-1) - 0.5 * s)
        exposure = h * np.sum(np.exp(-0.5 * ((mid - p[..., None]) / q[..., None]) ** 2) * s ** 2, axis=-1)
        z = 1 - np.exp(-exposure / (q * 1.85))
    b = 0.75 + r * (0.03 + 0.94 * z)
    stop = np.log1p(0.6 * speed / b) / 0.6
    t = np.minimum(stop[..., None], h * np.arange(13))
    out = -(speed + b / 0.6)[..., None] * np.expm1(-0.6 * t) / 0.6 - b[..., None] * t / 0.6
    assert np.isfinite(out).all() and np.min(np.diff(out, axis=-1)) >= -1e-11
    return out
