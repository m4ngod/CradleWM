"""Normalized two-port electrical fixtures, each read by five analog probes.

One tick is one drive interval. Voltages and currents use full-scale units
and all storage starts discharged. Probe gains include instrument scaling.
The instrument reads mixed terminal voltages, never a relay contact, a
temperature or an individual storage element. There is no measurement noise.
"""

import numpy as np


def _ticks(u):
    return np.asarray(u, dtype=np.float64).transpose(1, 2, 0)


def _bridge(a, b, c, d, e, f):
    """Five buffered differential measurements of six secondary terminals."""
    return np.stack((
        2.65 * (a + 0.34*b - 0.24*c + 0.14*f),
        2.55 * (b - 0.32*a + 0.23*d - 0.16*e),
        3.15 * (c - 0.36*d + 0.25*b - 0.26*e),
        3.10 * (d + 0.29*c - 0.28*a + 0.18*f),
        3.80 * (0.77*e - 0.72*f + 0.25*c + 0.19*b),
    ), axis=1)


def make(g):
    """Build A, C, D, R and N for component draw g (0 through 7).

    All component tolerances are fixed at construction. Every call accepts
    a batch of drive histories shaped (batch, ticks, 2) and starts from reset.
    """
    draws = np.random.SeedSequence([0x73A951, int(g)]).spawn(4)
    ra, rp, rd, rn = (np.random.default_rng(seed) for seed in draws)

    # A. A leaky RC ladder driven at both ends. Each explicit step is a
    # convex mixture of neighboring voltages, the old voltage and ground.
    left, right, mid = ra.uniform(0.94, 1.06, 3)

    def A(u):
        a = b = c = d = e = np.zeros(len(u))
        for x, y in _ticks(u):
            a, b, c, d, e = (
                a + left * (0.52*x + 0.14*b - 0.72*a),
                b + left * (0.48*a + 0.14*c - 0.68*b),
                c + mid * (0.31*(b + d) - 0.68*c),
                d + right * (0.48*e + 0.14*c - 0.68*d),
                e + right * (0.52*y + 0.14*d - 0.72*e),
            )
        return np.stack((
            3.10*(a - 0.40*b), 3.10*(e - 0.40*d),
            5.35*(b - 0.60*c), 5.35*(d - 0.60*c),
            5.70*(c + 0.22*(a - e)),
        ), axis=1)

    # C and R. Two current drivers share a heat sink. Each thermal mass
    # approaches its own I^2 loss plus a fraction of its neighbor's loss.
    # A hot driver folds back to a pilot current on the NEXT interval.
    # Restart needs both a cool junction and a small requested current.
    # The dead band retains the previous operating mode at intermediate heat.
    mix, leak, cross = rp.uniform([0.20, 0.545, 0.18], [0.30, 0.595, 0.25])
    trip_a, trip_b = rp.uniform(0.465, 0.515, 2)
    cool = rp.uniform(0.185, 0.215)
    idle = rp.uniform(0.54, 0.64)
    pilot = rp.uniform(0.065, 0.115)
    fast, slow, tail = rp.uniform([0.68, 0.55, 0.58], [0.76, 0.64, 0.67])

    def protected(u, rewired):
        h = k = a = b = c = d = e = f = np.zeros(len(u))
        on_a = on_b = np.ones(len(u), dtype=bool)
        for x, y in _ticks(u):
            # The input transformer mixes the commands before regulation.
            p, q = x + mix*y, y - mix*x
            i, j = np.where(on_a, p, pilot*p), np.where(on_b, q, pilot*q)
            ii, jj = i*i, j*j
            h = leak*h + (1 - leak)*(ii + cross*jj)
            k = leak*k + (1 - leak)*(jj + cross*ii)
            on_a = np.where(on_a, h < trip_a, (h < cool) & (np.abs(p) < idle))
            on_b = np.where(on_b, k < trip_b, (k < cool) & (np.abs(q) < idle))

            # Buffered RC sections sample the preceding stage at tick start.
            # These high-impedance pickups do not feed back into protection.
            e, f = e + tail*(c - e), f + tail*(d - f)
            c, d = c + slow*(a - c), d + slow*(b - d)
            a, b = a + fast*(i - a), b + fast*(j - b)
        if rewired:
            # Swap the two secondary windings at every stage and reverse
            # alternating polarities. The entire primary trajectory is shared.
            return _bridge(b, -a, -d, c, f, -e)
        return _bridge(a, b, c, d, e, f)

    def C(u):
        return protected(u, False)

    def R(u):
        return protected(u, True)

    # D. Three damped LC modes. Real and imaginary parts denote capacitor
    # voltage and scaled inductor current. Each tick rotates the stored
    # quadratures, dissipates energy and injects a charge impulse.
    radii = rd.uniform([0.69, 0.74, 0.65], [0.77, 0.81, 0.72])
    phases = rd.uniform([0.70, 1.26, 1.96], [0.83, 1.41, 2.12])
    pole_a, pole_b, pole_c = radii * np.exp(1j*phases)

    def D(u):
        a = b = c = np.zeros(len(u), dtype=np.complex128)
        for x, y in _ticks(u):
            a = pole_a*a + 0.59*x
            b = pole_b*b + 0.54*y
            c = pole_c*c + 0.42*(x - y)
        return _bridge(a.real, b.real, a.imag, b.imag, c.real, c.imag)

    # N. A saturating differential amplifier pair with negative quadrature
    # feedback and a balanced multiplier. The last two pickup filters track
    # the real and imaginary parts of the squared complex output.
    gain, feedback = rn.uniform([1.32, 0.76], [1.53, 0.90])
    alpha, beta = rn.uniform([0.62, 0.54], [0.69, 0.63])

    def N(u):
        a = b = c = d = e = f = np.zeros(len(u))
        for x, y in _ticks(u):
            p = np.tanh(gain*x + feedback*d - 0.45*c)
            q = np.tanh(gain*y - feedback*c - 0.45*d)
            e = 0.45*e + 0.55*(a*a - b*b)
            f = 0.45*f + 1.10*a*b
            c, d = c + beta*(a - c), d + beta*(b - d)
            a, b = a + alpha*(p - a), b + alpha*(q - b)
        return _bridge(a, b, c, d, e, f)

    return A, C, D, R, N
