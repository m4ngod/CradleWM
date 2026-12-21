"""Dimensionless reset experiments on magnetic specimens."""

import numpy as np


def make(g):
    # The layer thickness, texture angle and magnetic hardness are lot dependent.
    r = (g - 3.5) / 3.5
    s = (((g * 3) % 8) - 3.5) / 3.5
    angle = 0.16 * s
    ca, sa = np.cos(angle), np.sin(angle)

    def fields(x, y, transverse):
        # Two field applicators. The second uses oblique axes and saturating
        # pole pieces. Both act only on the instantaneous applied fields.
        if transverse:
            a = -np.tanh(1.47 * y + 0.43 * x)
            b = np.tanh(1.35 * x - 0.64 * y)
        else:
            a, b = x + 0.23 * y, y - 0.12 * x
        return ca * a - sa * b, sa * a + ca * b

    def bilayer(transverse=False, mode=0, preset=False, gain=False):
        # Inertial motion of a domain wall in each film, with elastic
        # interlayer coupling. A buried layer supplies a relaxing exchange
        # bias. Optical probes see only the two top films.
        drag1, drag2, k1, k2, coupling, decay = (
            (0.74, 0.65, 0.44, 0.66, 0.18, 0.91),
            (0.44, 0.83, 0.83, 0.26, 0.09, 0.82),
            (0.82, 0.49, 0.22, 0.95, 0.34, 0.95),
        )[mode]
        k1 *= 1 + 0.14 * r
        k2 *= 1 + 0.13 * s
        coupling *= 1 + 0.16 * s

        def observe(u):
            x, y = np.moveaxis(u, 2, 0)
            a, b = fields(x, y, transverse)
            q = w = p = v = np.zeros(len(u))
            z = np.full(len(u), 0.92 if preset else 0.0)
            for h, j in zip(a.T, b.T):
                spring = coupling * (q - w)
                # Damped kick then drift. Pinning weakens near the edge
                # of the central well, leaving a confining linear force.
                p = drag1 * p + 0.70 * h + 0.62 * z - spring - k1 * q - 0.21 * np.tanh(1.7 * q)
                v = drag2 * v + 0.67 * j - 0.48 * z + spring - k2 * w - 0.15 * np.tanh(1.5 * w)
                q, w = q + p, w + v
                z = decay * z + (1 - decay) * np.tanh(0.65 * (q - w))
            # Kerr displacement, wall velocity and an oblique dichroism probe.
            # The first velocity pickup saturates before amplification.
            pickup = 3.1 * np.tanh(p / 3.1)
            return np.column_stack((
                2.0 * q, 2.3 * w, (3.75 if gain else 2.1) * pickup, 2.2 * v,
                1.65 * np.tanh(q + 0.68 * w) + 0.65 * np.tanh(q * w),
            ))
        return observe

    def grains(reverse):
        # Rectangular hysterons approximate four families of pinned grains.
        # The film's local field includes remanent dipolar interactions.
        # A spacer changes the sign and orientation of exchange transfer
        # from these grains into a soft probe layer, with negligible back action.
        axes = np.array([0.08, 1.05, 1.94, 2.55]) + angle
        ex, ey = np.cos(axes), np.sin(axes)
        coercive = np.array([0.32, 0.51, 0.61, 0.76]) * (1 + 0.10 * r)
        bonds = np.array([0.14, -0.10, 0.14, -0.10])
        previous = np.roll(bonds, 1)

        def observe(u):
            n = len(u)
            m = np.broadcast_to([1., -1., 1., -1.], (n, 4))
            x = y = dx = dy = np.zeros(n)
            for h, j in u.transpose(1, 2, 0):
                # Synchronous switching, with the previous configuration
                # supplying the interaction field throughout this pulse.
                local = h[:, None] * ex + j[:, None] * ey
                local += previous * np.roll(m, 1, axis=1) + bonds * np.roll(m, -1, axis=1)
                m = np.where(local > coercive, 1., np.where(local < -coercive, -1., m))
                bx = 0.42 * np.sum(m * ex, axis=1)
                by = 0.42 * np.sum(m * ey, axis=1)
                if reverse:
                    bx, by = -0.88 * bx + 0.67 * by, -0.67 * bx - 0.88 * by
                # Saturation and weak precessional mixing of soft magnetization.
                dx = 0.57 * (np.tanh(0.81 * h + bx) - x) - 0.13 * y
                dy = 0.48 * (np.tanh(0.94 * j + by) - y) + 0.13 * x
                x, y = x + dx, y + dy
            return np.column_stack((2.7 * x, 2.9 * y, 3.6 * dx, 3.8 * dy,
                                    4.0 * (x * x - y * y) + 1.35 * x * y))
        return observe

    def shield(u):
        # Two diffusion modes of an anisotropic magnetic shield. The last
        # channel is the stress signal from magnetostriction.
        a = b = c = d = np.zeros(len(u))
        for h, j in u.transpose(1, 2, 0):
            a = a + (0.74 + 0.06 * r) * (np.tanh(1.6 * h - 0.65 * j) - a)
            b = b + (0.63 + 0.05 * s) * (np.tanh(1.3 * j + 0.48 * h) - b)
            c, d = c + 0.28 * (a - c), d + 0.22 * (b - d)
        return np.column_stack((2.2 * a, 2.5 * b, 4.2 * c, 4.8 * d, 4.3 * a * b))

    a, b = bilayer(), bilayer(True, 1)
    return (a, b, bilayer(preset=True), bilayer(gain=True), bilayer(mode=2),
            bilayer(mode=2, preset=True, gain=True), grains(False), shield,
            b if g % 2 else a, bilayer(True), grains(True))
