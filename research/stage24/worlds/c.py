"""Two driven materials with a single internal state, in dimensionless units.

S models a magnetic actuator with pinned domains. Two coil currents generate
a field. The fraction of mobile domains increases with field strength, so the
moment barely changes near zero field. R is the same instrument with a fixed
orthogonal change of readout coordinates. D models a polymer test rig driven
by two displacements. Its viscous strain creeps under the elastic stress,
including when the fixture returns to zero displacement.

Each sample holds the commands constant for one time unit. The readings and
the evaluator's state are sampled at the end of that interval. Both devices
start at rest. Neither instrument directly reports its internal state.
"""

import numpy as np


def make(g):
    """Return S, R and D for one corner of a three-parameter design."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 8:
        raise ValueError("g must be an integer from 0 to 7")
    coupling = 0.72 if g & 1 else 0.42
    mobility = 0.31 if g & 2 else 0.21
    susceptibility = 3.0 if g & 4 else 1.8
    creep = 0.115 if g & 2 else 0.075
    nonlinearity = 1.6 if g & 4 else 0.8
    decay = np.exp(-creep)

    # A Householder reflection preserves both distances and isotropic noise.
    v = np.array([1.0, -2.0, 2.0, 1.0, -1.0])
    remix = np.eye(5) - 2.0 * np.outer(v, v) / (v @ v)

    def S(u):
        a, b = np.asarray(u, dtype=float).transpose(2, 0, 1)
        field = a + coupling * b
        target = np.tanh(susceptibility * field)
        rate = mobility * field**2 / (field**2 + 0.32**2)
        fraction = -np.expm1(-rate)
        h = np.empty_like(field)
        moment = np.zeros(len(a))
        for t in range(a.shape[1]):
            moment += fraction[:, t] * (target[:, t] - moment)
            h[:, t] = moment

        # Current monitors, two Lorentz forces and a saturating pressure gauge.
        flux = 0.7 * field + 3.0 * h
        pressure = flux**2 / (1.0 + 0.35 * flux**2)
        return np.stack((a, b, a * flux, b * flux, pressure), axis=-1), h

    def R(u):
        y, h = S(u)
        return y @ remix, h

    def D(u):
        a, b = np.asarray(u, dtype=float).transpose(2, 0, 1)
        strain = a + coupling * b
        tilt = b - coupling * a
        h = np.empty_like(strain)
        viscous = np.zeros(len(a))
        for t in range(a.shape[1]):
            # Exact flow of dz/dt = -creep*z*(1 + nonlinearity*z^2)
            # for elastic strain z = imposed strain - viscous strain.
            z = strain[:, t] - viscous
            z = decay * z / np.sqrt(1.0 + nonlinearity * (1.0 - decay**2) * z**2)
            viscous = strain[:, t] - z
            h[:, t] = viscous

        # Fixture geometry, saturating load cell, bending moment and energy.
        stress = strain - h
        load = np.tanh(1.6 * stress)
        return np.stack((strain, tilt, load, 2.0 * tilt * stress, 1.5 * stress**2),
                        axis=-1), h

    return S, R, D
