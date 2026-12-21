"""Four noiseless toy instruments. Controls are dimensionless, readings are mm."""

import operator

import numpy as np


def _pair(name, observe, probe_a, probe_b):
    def source_fn(u):
        return observe(np.asarray(u, dtype=float), probe_a)

    def target_fn(u):
        return observe(np.asarray(u, dtype=float), probe_b)

    return name, source_fn, target_fn


def make(g):
    """Return four (name, source_fn, target_fn) triples for build g in 0..15."""
    g = operator.index(g)
    if not 0 <= g < 16:
        raise ValueError("g must be in 0..15")

    # Permute 16 equally spaced settings differently for each dimension.
    def setting(low, high, stride, offset):
        return low + (high - low) * ((stride * g + offset) % 16) / 15.0

    # A rigid plate rests on three equally spaced vertical actuators. Each
    # actuator has a hardening spring. Only the final static load matters.
    stiffness = setting(0.7, 3.6, 7, 2)
    stroke = setting(5.0, 6.0, 11, 1)
    azimuth = setting(-np.pi, np.pi, 5, 7)
    separation = np.deg2rad(setting(58, 98, 3, 1))

    def weights(radius, angle):
        # Barycentric interpolation in a triangle of unit circumradius.
        return (1 + 2 * radius * np.cos(angle - np.arange(3) * (2 * np.pi / 3))) / 3

    def plate(u, w):
        # Solve d + k*d^3 = (1+k)*load, normalized to d=1 at full load.
        force = (1 + stiffness) * u[:, -1, :]
        a = np.sqrt(3 * stiffness)
        d = (2 / a) * np.sinh(np.arcsinh(1.5 * a * force) / 3)
        return stroke * np.sum(d * w, axis=1)

    # Two thermally expanding columns carry a bar. Each has a local
    # resistive heater plus one shared heater. Displacements are relative
    # to equilibrium at one third of rated power on all three heaters.
    retention = setting(0.53, 0.76, 9, 5)
    exchange = setting(0.04, 0.18, 5, 0)
    common_power = setting(0.18, 0.42, 3, 8)
    expansion = setting(21.5, 23.5, 13, 2)

    def thermal(u, fraction):
        # Integrate the half-sum and half-difference of column temperatures.
        mean = np.zeros(len(u))
        diff = np.zeros(len(u))
        for voltages in u.transpose(1, 0, 2):
            left, right, shared = (voltages ** 2 - 1 / 3).T
            heat = (left + right) / 2 + common_power * shared
            mean = retention * mean + (1 - retention) * heat
            diff = retention * (1 - 2 * exchange) * diff + (1 - retention) * (left - right) / 2
        return expansion * (mean + (1 - 2 * fraction) * diff)

    # A puck is pulled across a table by a planar spring. The third channel
    # controls normal load. The puck sticks until spring force exceeds the
    # Coulomb threshold, then slips just enough to restore force balance.
    slip_radius = setting(0.26, 0.54, 11, 6)
    modulation = setting(0.36, 0.67, 7, 5)
    travel = setting(6.1, 7.1, 3, 13)
    gauge = np.deg2rad(setting(-35, 35, 9, 3))
    tilt = np.deg2rad(setting(38, 66, 13, 8))

    def puck(u, angle):
        x, y = np.zeros(len(u)), np.zeros(len(u))
        for anchor_x, anchor_y, load in u.transpose(1, 2, 0):
            dx, dy = anchor_x - x, anchor_y - y
            radius = slip_radius * (1 + modulation * load)
            distance = np.hypot(dx, dy)
            slip = 1 - radius / np.maximum(radius, distance)
            x += slip * dx
            y += slip * dy
        return travel * (x * np.cos(angle) + y * np.sin(angle))

    # A rigid fork turns about a fixed point. Each step applies three
    # rotations about fixed laboratory axes, in X, Y, Z order. The two
    # probes report the horizontal displacement of different fork tips.
    step = np.array([setting(0.21, 0.45, 13, 3),
                     setting(0.29, 0.42, 7, 7),
                     setting(0.26, 0.43, 5, 13)])
    length = setting(5.5, 6.6, 9, 2)
    arm_a = np.deg2rad(setting(-39, -21, 3, 14))
    arm_b = np.deg2rad(setting(20, 37, 11, 7))

    def fork(u, angle):
        x = np.zeros(len(u))
        y = np.full(len(u), length * np.sin(angle))
        z = np.full(len(u), length * np.cos(angle))
        for turn in u.transpose(1, 0, 2):
            angles = turn * step
            cx, cy, cz = np.cos(angles).T
            sx, sy, sz = np.sin(angles).T
            y, z = cx * y - sx * z, sx * y + cx * z
            x, z = cy * x + sy * z, cy * z - sy * x
            x, y = cz * x - sz * y, sz * x + cz * y
        return x

    return [
        _pair("Plate", plate, weights(0.62, azimuth), weights(0.72, azimuth + separation)),
        _pair("Thermal", thermal, 0.12, 0.82),
        _pair("Puck", puck, gauge, gauge + tilt),
        _pair("Fork", fork, arm_a, arm_b),
    ]


if __name__ == "__main__":
    controls = np.random.default_rng(14283).uniform(-1, 1, (8192, 8, 3))
    rows = np.array([70, 125, 0, 15, 70, 1112, 8191, 257])
    scales = {}
    for build in range(16):
        instruments = make(build)
        assert len(instruments) == 4
        for name, source, target in instruments:
            for label, read in (("source", source), ("target", target)):
                out = read(controls)
                assert out.shape == (len(controls),)
                assert np.isfinite(out).all()
                np.testing.assert_array_equal(read(controls[rows]), out[rows])
                np.testing.assert_array_equal(read(controls[0:1]), out[0:1])
                assert read(controls[:0]).shape == (0,)
                scales.setdefault((name, label), []).append(float(out.std()))
    for key, values in scales.items():
        print(*key, f"{min(values):.3f} .. {max(values):.3f} mm")
    assert all(1.5 <= v <= 4 for values in scales.values() for v in values)
