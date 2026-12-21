"""Normalized pulsed circuit model with two driven tanks and a pickup tank.

Each complex mode is represented by its capacitor voltage and inductor current,
scaled so their squares sum to twice the stored energy. Five probes see both
driven tanks and the pickup voltage. The unmeasured pickup coil can retain a
bias current during reset. All other state, including the switch, starts at zero.

A cycle injects two currents, passes through a nonlinear shunt, then performs
lossy free oscillation and two timed couplings. In each coupling the two
capacitor coordinates and the two inductor coordinates rotate through the same
angle. With no injection the shunt cannot increase energy and all six modal
coordinates undergo strict contraction in norm. This gives a bounded response
for bounded commands. Angles, gains and times are dimensionless.

The two current drivers implement a saturating pair with cross-feed and a
differential bridge with a shared supply, respectively. The separate switched
device uses the pickup voltage and a feedthrough voltage in a Schmitt circuit
to switch the tuning and the polarity of a coupling winding. Its switch retains
its setting in the dead band. The equations describe a synthetic circuit.
"""

import numpy as np


def _cycle(angles, couplings, retention):
    m = np.eye(6)

    def rotate(i, j, angle):
        c, s = np.cos(angle), np.sin(angle)
        m[i], m[j] = c * m[i] + s * m[j], c * m[j] - s * m[i]

    for i, a in zip((0, 2, 4), angles):
        rotate(i, i + 1, a)
    for (i, j), a in zip(((0, 2), (2, 4)), couplings):
        rotate(i, j, a)
        rotate(i + 1, j + 1, a)
    return m * np.repeat(retention, 2)[:, None]


def _pair(a, b):
    return (2.33 * np.tanh(1.03 * a + .32 * b),
            2.26 * np.tanh(.97 * b - .28 * a))


def _bridge(a, b):
    rail = 2.01 / (1. + .37 * (a * a + b * b))
    return rail * (b - .81 * a + .19 * a * b), rail * (a + .88 * b)


def _simulate(U, drive, cycle, bias, gain, alternate):
    U = np.asarray(U, dtype=float)
    n, t, _ = U.shape
    x = np.zeros((n, 6))
    x[:, 5] = bias
    high = np.zeros(n, dtype=bool)
    k, l = drive(U[:, :, 0].T, U[:, :, 1].T)
    for i in range(t):
        x[:, 1] += k[i]
        x[:, 3] += l[i]
        # Voltage-dependent conductance of the first tank's shunt.
        v = x[:, 0]
        v /= 1. + .024 * v * v
        if alternate is None:
            x = np.einsum('ij,nj->ni', cycle, x)
        else:
            sense = x[:, 4] + .33 * v
            high = (sense > .71) | (high & (sense >= -.53))
            x = np.where(high[:, None],
                         np.einsum('ij,nj->ni', alternate, x),
                         np.einsum('ij,nj->ni', cycle, x))
    y = x[:, :5].copy()
    y[:, 0] *= gain
    return y


def make(g):
    """Return a sequence of nine resettable, batch-independent instruments."""
    d = (g - 3.5) / 3.5
    w = .83 + .13 * d
    tune = (1.13 - .09 * d, .61 + .16 * d)
    links = (.32 + .03 * d, .36 - .06 * d)
    keep = (.947, .939, .962)
    base = _cycle((w, *tune), links, keep)
    retuned = _cycle((w + .53, *tune), links, keep)
    second = _cycle((1.34 + .12*d, .59 - .06*d, .92 - .1*d),
                    (-.28, .45 + .04*d), (.922, .954, .948))
    low = _cycle((.51 + .08*d, 1.21, .66), (.46, .29), keep)
    high = _cycle((1.41 + .08*d, .74, .66), (-.46, .29), keep)

    def instrument(drive, cycle, bias=0., gain=1., alternate=None):
        return lambda U: _simulate(U, drive, cycle, bias, gain, alternate)

    charge, scale = 3.4, 2.18
    repeat = (_bridge, second) if g % 2 else (_pair, base)
    return [instrument(_pair, base),
            instrument(_bridge, second),
            instrument(_pair, base, bias=charge),
            instrument(_pair, base, gain=scale),
            instrument(_pair, retuned),
            instrument(_pair, retuned, charge, scale),
            instrument(_pair, low, alternate=high),
            instrument(*repeat),
            instrument(_bridge, base)]
