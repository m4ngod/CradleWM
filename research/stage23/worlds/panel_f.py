"""A cartridge-fed pneumatic driver, with a spring-loaded tool shaft."""

import numpy as np


# Cartridge capacity in accumulator volumes, maximum inlet and exhaust flows,
# pilot trip point, shaft friction retention and return spring stiffness.
_SETTINGS = (
    (2.40, .39, .43, .66, .70, .22),
    (2.95, .48, .39, .74, .62, .16),
    (2.15, .37, .51, .58, .78, .26),
    (2.70, .46, .53, .70, .74, .15),
    (2.05, .43, .38, .62, .66, .28),
    (2.65, .35, .44, .73, .79, .19),
    (2.30, .50, .47, .60, .61, .24),
    (2.90, .41, .50, .65, .72, .27),
)


def make(g):
    """Return the precursor, snap valve, single-trip valve, rewired and optical devices."""
    capacity, inlet, exhaust, trip, retain, spring = _SETTINGS[g]

    # Common instrument offsets and full-scale gains for all three valves.
    center = np.array([.5, .46, .44, -.06, .86])
    scale = np.array([.12 * np.sqrt(2.5 / capacity), .26, .43,
                      .26 * (exhaust / .46) * (retain / .70),
                      .52 * (exhaust / .46) * (.21 / spring)**.7])

    def run(x, valve):
        n = len(x)
        stock = np.full(n, capacity)
        p = np.full(n, .48)
        latched = np.zeros(n, dtype=bool)
        opening = speed = angle = np.zeros(n)
        for fill, trigger in (.5 + .5 * x).transpose(1, 2, 0):
            # All pneumatic variants draw from a finite cartridge. The precursor has
            # ideal delivery and a direct linkage between trigger and valve.
            charge = np.minimum(inlet * fill, np.minimum(stock, 1. - p))
            if valve != "direct":
                # One-way regulator. Even a fully open inlet cannot
                # equalize the cartridge and accumulator in a single tick.
                head = 1.35 * stock / capacity - p
                charge = np.minimum(charge, .52 * np.maximum(0., head))
            p = p + charge
            stock = stock - charge

            if valve == "direct":
                opening = (trigger > trip - .12).astype(float)
                spent = exhaust * opening * p
            else:
                if valve == "snap":
                    # Release on low pressure. Restarting needs both a
                    # fresh pressure margin and a high trigger setting.
                    latched = ((latched & (trigger > trip - .36) & (p > .15))
                               | ((trigger > trip) & (p > .46)))
                    demand = latched.astype(float)
                else:
                    demand = (trigger > trip - .14).astype(float)
                opening = opening + np.clip(demand - opening, -.62, .48)
                spent = np.minimum(p, exhaust * opening * np.sqrt(p))

            p = .985 * (p - spent)
            speed = retain * speed + spent - spring * angle
            angle = angle + speed
        gauges = np.column_stack((stock / capacity, p, opening, speed, angle))
        return (gauges - center) / scale

    def A(x):
        return run(x, "direct")

    def C(x):
        return run(x, "snap")

    def D(x):
        return run(x, "single")

    # Rewire only the gauges using two fixed Householder reflections.
    u = np.roll(np.array([2., -1., 3., 2., -2.]), g % 5)
    v = np.roll(np.array([1., 3., -2., 1., -3.]), g // 2)
    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)

    def R(x):
        y = C(x)
        for axis in (u, v):
            y = y - 2. * (y * axis).sum(axis=1, keepdims=True) * axis
        return y

    def N(x):
        # Two adjustable optical retarders rotate a unit Stokes vector.
        # The last two probes integrate differences in analyzer intensities.
        s = np.ones(len(x))
        t = w = line = circ = np.zeros(len(x))
        for left, right in x.transpose(1, 2, 0):
            alpha = (1.35 + .08 * g) * left
            beta = (1.83 - .07 * g) * right
            ca, sa = np.cos(alpha), np.sin(alpha)
            cb, sb = np.cos(beta), np.sin(beta)
            s, t = ca * s - sa * t, sa * s + ca * t
            t, w = cb * t - sb * w, sb * t + cb * w
            line = .70 * line + .30 * s
            circ = .56 * circ + .44 * w
        return np.column_stack((s, t, w, line, circ)) / [.58, .58, .58, .36, .41]

    return [A, C, D, R, N]
