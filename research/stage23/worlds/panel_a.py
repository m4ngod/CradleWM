"""Dimensionless buoy tank, sampled once per control interval."""

import numpy as np


def make(g):
    """Return resettable terminal readouts for the five instruments."""
    # Vary the drag, waterplane area and tank response independently.
    i, j, k = (2 * ((g >> bit) & 1) - 1 for bit in range(3))
    drag = .61 + .055 * i
    spring = .43 + .055 * j
    retain = .56 + .05 * k
    stop = .52 + .025 * i * j
    bleed = .78 + .04 * j * k

    def direct(u):
        # An unbaffled trim actuator provides immediate downforce.
        u = np.asarray(u, dtype=float)
        z, v, trim = np.zeros((3, len(u)))
        for wave, trim in u.transpose(1, 2, 0):
            v = drag * v - spring * z + .67 * wave - (.36 + .035 * k) * trim
            z = z + v
        return np.column_stack((1.66 * v, 1.35 * z, 1.73 * trim,
                                v + .74 * z, 1.4 * trim - .64 * z))

    def buoy(u, circuit, rotated):
        u = np.asarray(u, dtype=float)
        z, v, fill, head = np.zeros((4, len(u)))
        for wave, pump in u.transpose(1, 2, 0):
            fill = retain * fill + .60 * pump
            force = .74 * wave - .39 * fill
            # Excess flow at the upper stop charges a slow side tank.
            # Its load acts from the next interval, with opposite signs
            # for an air bladder and a flooded well.
            force += circuit * head / (1 + head) * (1 - .34 * wave)
            head = bleed * head + np.maximum(fill - stop, 0.)
            v = drag * v - spring * z + force
            z = z + v

        # Motion and tank gauges. The side tank has no sensor of its own.
        x, y, b = 1.16 * z, 1.68 * v, 2.38 * fill
        if rotated:
            return np.column_stack((-.83 * y + .57 * b, -.92 * x - .46 * b,
                                    .73 * x + .65 * y, -.98 * b + .27 * y,
                                    .91 * x - .50 * y + .24 * b))
        return np.column_stack((x, y, b, .86 * x + .78 * b, .85 * y - .85 * x))

    def other(u):
        # A gimballed current vane with a flexible mount and a viscous clutch.
        u = np.asarray(u, dtype=float)
        angle, flex, slip = np.zeros((3, len(u)))
        for stream, rudder in u.transpose(1, 2, 0):
            slip = (.43 - .06 * i) * slip + .73 * stream * rudder
            flex = (.51 + .05 * k) * flex + .48 * stream - .24 * angle
            angle = np.tanh((.37 + .08 * j) * angle + .91 * rudder
                            + .55 * flex - .41 * slip)
        return np.column_stack((3.8 * slip, 2.9 * flex, -2.06 * angle,
                                1.9 * angle - 1.7 * flex, 2.8 * slip + 2.0 * flex))

    def instrument(model, *settings):
        def read(u):
            return model(u, *settings)
        return read

    return [instrument(direct), instrument(buoy, .85, False),
            instrument(buoy, -.82, False), instrument(buoy, .85, True),
            instrument(other)]
