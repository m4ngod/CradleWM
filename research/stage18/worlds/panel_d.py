"""Sampled bidirectional converter feeding five differential capacitor banks.

The two commands set signed duty ratios. Each returned channel measures a bank
voltage relative to its midpoint, in volts. The sixth capacitor is internal.
Capacitances are equal, so paired resonant transfers rotate voltage vectors
without changing stored energy. Leakage, regulated injection, and rail clamps
are applied separately. All banks except the internal one start discharged.
"""
import numpy as np


def _transfer(pairs, angles):
    """Row-vector map of one sequence of isolated LC transfer intervals."""
    matrix = np.eye(6)
    for (i, j), angle in zip(pairs, angles):
        c, s = np.cos(angle), np.sin(angle)
        matrix[:, [i, j]] = matrix[:, [i, j]] @ np.array([[c, s], [-s, c]])
    return matrix


def make(g):
    rng = np.random.default_rng(187317 + 53 * g)
    a_pairs = ((0, 1), (2, 3), (4, 5), (1, 2), (3, 4), (5, 0))
    b_pairs = ((1, 4), (3, 0), (2, 5), (0, 2), (4, 3), (5, 1))
    spread = rng.uniform(0.86, 1.14, 6)
    decay = rng.uniform(0.888, 0.932, 6)
    a = _transfer(a_pairs, spread * [0.45, -0.68, 0.59, -0.42, 0.3, 0.48]) * decay
    # A timing intervention lengthens the same resonant gate intervals.
    slow = _transfer(a_pairs, spread * [0.83, -1.17, 1.03, -0.80, 0.65, 0.91]) * decay
    b = _transfer(b_pairs, spread * [-0.72, 0.7, 0.49, -0.61, -0.38, 0.42]) * decay
    c = _transfer(a_pairs, spread * [-0.35, 0.49, -0.47, 0.55, 0.62, -0.52]) * decay
    d = _transfer(b_pairs, spread * [0.19, -0.28, -0.32, 0.26, 0.21, -0.32]) * 0.88
    tolerance = rng.uniform(0.91, 1.09, (2, 6))
    ports_a = tolerance * [[1.62, 0.55, -1.3, 0.43, 1.31, -0.25],
                           [0.15, 1.41, 0.8, -1.45, 0.68, 1.26]]
    ports_b = tolerance * [[-0.83, 1.44, 0.52, 1.34, -1.38, 0.47],
                           [1.27, 0.32, -1.41, 0.79, 0.48, -1.33]]
    ports_c = tolerance * [[0.51, 1.52, -0.83, -1.29, 0.97, 1.19],
                           [-1.54, 0.32, -1.26, 0.46, 1.12, -0.81]]
    ports_d = tolerance * [[1.43, -1.54, 1.68, 0.31, -0.9, 1.13],
                           [-1.21, -0.68, 0.43, 1.86, -1.36, -1.32]]
    precharge = rng.uniform(3.7, 4.4)
    channel = g % 5
    gain = rng.uniform(1.94, 2.02)
    threshold = rng.uniform(0.55, 0.84)
    rail = rng.uniform(6.4, 7.4)

    def build(network, ports, initial=0.0, calibrate=False, latch=None, droop=False):
        def run(U):
            state = np.zeros((len(U), 6))
            state[:, 5] = initial
            direction = np.ones(len(U))
            for command in U.transpose(1, 0, 2):
                if droop:
                    # Independent load controller with soft current limiting
                    # and shunt losses increasing near the bank voltage limit.
                    command = np.tanh(1.65 * command) * 0.86
                    state *= 1.0 / (1.0 + 0.013 * state**2)
                state = (np.einsum('ni,ij->nj', state, network)
                         + np.einsum('ni,ij->nj', command, ports))
                if latch is not None:
                    # A Schmitt comparator senses the isolated reservoir.
                    # Its polarity drives a separate regulated charge pump.
                    # Neither the pump nor its load feeds back into the sensor.
                    voltage = state[:, 5]
                    direction = np.where(voltage > threshold, 1.0,
                                         np.where(voltage < -threshold, -1.0, direction))
                    state[:, :5] += direction[:, None] * latch
                np.clip(state, -rail, rail, out=state)
            if calibrate:
                state[:, channel] *= gain
            return state[:, :5]
        return run

    # For the two latched variants the reservoir senses only its drive and
    # leakage. Its isolated readout actuates different pump windings.
    c[:5, 5] = 0.0
    c[5, :5] = 0.0
    c[5, 5] = 0.78
    pump = np.array([0.38, -0.38, 0.48, 0.22, -0.52])
    rewired = np.array([-0.63, -0.28, -0.48, 0.72, 0.53])
    primary = build(a, ports_a)
    secondary = build(b, ports_b)
    return [primary, secondary, build(a, ports_a, precharge),
            build(a, ports_a, calibrate=True), build(slow, ports_a),
            build(slow, ports_a, precharge, True), build(c, ports_c, latch=pump),
            build(d, ports_d, droop=True), primary if g % 2 == 0 else secondary,
            build(a, ports_b), build(c, ports_c, latch=rewired)]
