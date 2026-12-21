"""Two-phase permanent-magnet machines, sampled with held terminal voltages.

The rotor carries a salient magnet. A separate, initially charged starter
winding can release stored energy during spin-up. The probes measure the
two stator fluxes, shaft speed, encoder sine and tangential air-gap flux.
"""

import numpy as np


def make(g):
    # Mounting angle, winding orientation, electrical loss, rotor inertia
    # and detent phase differ between the eight machines.
    phase = 2 * np.pi * g / 8
    mount = 0.23 + 1.83 * np.sin(phase + 0.18)
    skew = 0.32 * np.cos(3 * phase)
    resist = 0.43 + 0.064 * np.sin(phase + 0.7)
    inv_mass = 1.0 + 0.19 * np.cos(phase - 0.26)
    detent = 0.055 + 0.027 * np.cos(2 * phase)
    charge = (1.03 + 0.15 * np.sin(phase)) * (-1 if g % 2 else 1)

    def machine(other=False, rewired=False, starter=False, gain=False,
                slow=False, switched=False):
        # The second drive has a different winding axis and bus imbalance.
        axis = skew + (1.97 + 0.29 * np.cos(phase) if rewired else 0.0)
        ca, sa = np.cos(axis), np.sin(axis)
        gx, gy = (0.84, 1.19) if rewired else (1.0, 1.0)
        start = mount + (1.52 if other else 0)
        dt = 0.67 if slow else (0.74 if other else 1.0)
        r = resist * (1.29 if other else 1.0)
        m = inv_mass * (0.68 if other else 1.0)
        coupling = 0.64 if other else 0.47
        calibration = 1.95 if gain else 1.0

        def run(U):
            n, steps, _ = U.shape
            x, y, w = np.zeros((3, n))
            angle = np.full(n, start)
            boost = charge if starter else 0.0
            if switched:
                sx, sy = np.zeros((2, n))
                engaged = np.zeros(n, dtype=bool)
            for j in range(steps):
                u, v = U[:, j, 0], U[:, j, 1]
                ex = gx * (ca * u - sa * v)
                ey = gy * (sa * u + ca * v)
                c, s = np.cos(angle), np.sin(angle)
                if switched:
                    # Current-regulated bridge with hysteresis. The previous
                    # switch state is retained inside each comparator band.
                    dx, dy = ex - 0.71 * x, ey - 0.71 * y
                    sx = np.where(dx > 0.19, 1., np.where(dx < -0.19, -1., sx))
                    sy = np.where(dy > 0.21, 1., np.where(dy < -0.21, -1., sy))
                    ex, ey = 0.87 * sx + 0.22 * ex, 0.87 * sy + 0.22 * ey

                # Back EMF opposes motion along the tangential direction.
                # Saturating iron limits flux at high field strength.
                x = 3.5 * np.tanh((x + dt * (1.27 * ex - r*x + coupling*w*s)) / 3.5)
                y = 3.5 * np.tanh((y + dt * (1.27 * ey - r*y - coupling*w*c)) / 3.5)
                radial = c*x + s*y
                tangent = c*y - s*x
                torque = (coupling + 0.13 * np.tanh(radial)) * tangent
                torque += boost - detent * np.sin(4 * angle + phase)
                if switched:
                    # A centrifugal clutch engages a toothed load with
                    # different pickup and dropout speeds.
                    engaged = (np.abs(w) > 0.61) | (engaged & (np.abs(w) > 0.22))
                    torque -= engaged * (0.38 * np.tanh(6*w) + 0.54 * np.sin(9*angle))
                # Overspeed brake above four shaft-speed units.
                brake = 0.45 * (w - np.clip(w, -4.0, 4.0))
                w = w + dt * m * (torque - 0.27*w - brake)
                angle = angle + dt * 0.39 * w
                boost *= 1.0 - 0.14 * dt

            q = np.cos(angle)*y - np.sin(angle)*x
            return np.column_stack((1.97 * calibration * x, 1.97 * y,
                                    2.48 * w, 2.32 * np.sin(angle - start), 1.86 * q))

        return run

    a = machine()
    b = machine(other=True, rewired=True)
    return [a, b, machine(starter=True), machine(gain=True), machine(slow=True),
            machine(starter=True, gain=True, slow=True), machine(switched=True),
            a if g % 2 == 0 else b, machine(rewired=True)]
