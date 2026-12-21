"""A rail carriage propelled by two compliant moving belts.

Each contact stores shear displacement until its traction limit is reached.
The unloaded support rocks slowly, transferring normal load between belts.
Five probes measure travel, speed, the two shears and net drive force.
The extra mechanism replaces continuous contact by intermittent toothed
drives and adds elastic collisions at the ends of a shortened rail.
"""

import numpy as np


def make(g):
    """Return nine batched terminal-response functions for one rig geometry."""
    # The eight rigs have different belt compliance, gearing and suspension.
    pitch = 0.83 + 0.065 * g
    arm = ((3 * g + 2) % 8 - 3.5) / 3.5
    spring = 0.105 + 0.018 * ((5 * g) % 8)
    left = 1.0 + 0.17 * arm
    right = 1.0 - 0.17 * arm

    def rig(*, preload=False, gauge=False, frame=0, crossed=False, teeth=False):
        # Standard, heavy and lightweight frames have distinct inverse masses,
        # return springs, viscous damping and contact relaxation times.
        accel = (0.32, 0.145, 0.42)[frame] / pitch
        restoring = spring * (1.0, 0.51, 1.20)[frame]
        drag = (0.78, 0.91, 0.49)[frame]
        memory = (0.59, 0.89, 0.22)[frame]
        bias0 = (0.68 if g % 2 else -0.68) if preload else 0.0

        def run(U):
            U = np.asarray(U, dtype=np.float64)
            n, steps, _ = U.shape
            x, v, a, b = np.zeros((4, n))
            bias = np.full(n, bias0)
            if teeth:
                phase = np.full(n, 0.21)
                stop = 0.69 + 0.08 * arm
            for i in range(steps):
                u, w = U[:, i, :].T
                if crossed:
                    # A pair of reversing and summing pulleys.
                    u, w = 0.89 * w - 0.48 * u, -0.91 * u - 0.42 * w
                dl, dr = left * u - v, right * w - v
                bias = 0.977 * bias + 0.023 * (u - w) * 0.5
                limit_a, limit_b = 0.80 * (1 + bias), 0.80 * (1 - bias)
                a = np.clip(memory * a + dl, -limit_a, limit_a)
                b = np.clip(memory * b + dr, -limit_b, limit_b)
                if teeth:
                    # Half-pitch offset. Each disengaged tooth releases shear.
                    # The next engagement depends on cumulative relative travel.
                    phase = (phase + (dl - 0.57 * dr) / pitch) % 1.0
                    mesh = phase < 0.5
                    a = np.where(mesh, a, 0.0)
                    b = np.where(mesh, 0.0, b)
                force = left * a + right * b
                v = drag * v + accel * (1.85 if teeth else 1.0) * force - restoring * x
                x = x + v
                if teeth:
                    hit = np.abs(x) > stop
                    v = np.where(hit, -0.82 * v, v)
                    x = np.where(hit, np.sign(x) * (2 * stop - np.abs(x)), x)

            force = left * a + right * b
            # Finite-range displacement transducer flattens at large travel.
            travel = 2.8 * x / np.sqrt(1.0 + (x / 3.5) ** 2)
            return np.stack((travel, 5.0 * v, 2.8 * a, 2.8 * b,
                             (3.65 if gauge else 1.75) * force), axis=1)

        return run

    base = rig()
    other = rig(crossed=True, frame=2)
    return [base, other, rig(preload=True), rig(gauge=True), rig(frame=1),
            rig(preload=True, gauge=True, frame=1), rig(teeth=True),
            other if g % 2 else base, rig(crossed=True)]
