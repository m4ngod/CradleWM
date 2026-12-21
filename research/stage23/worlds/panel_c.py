"""Resettable, dimensionless two-shaft bench. Only terminal readings are exposed."""

import numpy as np


def make(g):
    """Build five noise-free instruments for one mechanical configuration."""
    if g not in range(8):
        raise ValueError("configuration index must be in range(8)")
    # Three independent tolerances: drive ratio, tooth clearance and damping.
    ratio = 0.15 if g & 1 else -0.15
    gap = 0.45 if g & 2 else 0.33
    loss = 0.06 if g & 4 else -0.06

    def bench(u, rigid=False, relief=False, alternate=False):
        u = np.asarray(u, dtype=float)
        motor, hub, lash, tooth, seat = np.zeros((5, len(u)))
        for a, b in u.transpose(1, 2, 0):
            torque = np.tanh((1.2 + ratio) * a + 0.22 * b)
            load = np.tanh((1.0 - ratio) * b - 0.18 * a)
            free = (0.66 - loss) * motor + torque
            coast = (0.76 - loss) * hub + 0.68 * load
            travel = lash + 0.64 * (free - coast)

            # Free travel is retained, including during a dwell. Only travel
            # beyond either flank compresses the coupling. A direct coupling
            # has no free travel or persistent contact preload.
            if rigid:
                tooth = travel
                impulse = 0.45 * tooth
            else:
                lash = np.clip(travel, -gap, gap)
                tooth = travel - lash
                # The last hard contact can leave a signed set in the liner.
                # A relief clutch instead backs off when overloaded.
                overload = np.tanh(3.2 * (tooth - np.clip(tooth, -0.66, 0.66)))
                seat = np.tanh(0.84 * seat + (-0.68 if relief else 0.48) * overload)
                compression = np.tanh(1.45 * tooth)
                impulse = (0.48 + 0.24 * seat * compression) * compression
            motor = free - impulse
            hub = coast + 0.72 * impulse

        # Common transducer gains, fixed before any paths are evaluated.
        x = 1.75 * motor
        y = 2.25 * hub
        z = 2.35 * tooth
        h = 2.8 * lash + 0.75 * (motor + hub)
        p = 2.1 * (motor - hub) + 1.6 * seat
        if alternate:
            # Rewire paired pickups, then permute and reverse polarities.
            return np.stack((0.8*z - 0.6*h, -p, 0.6*x + 0.8*y,
                             -0.8*x + 0.6*y, -0.6*z - 0.8*h), axis=1)
        return np.stack((x, y, z, h, p), axis=1)

    def resonator(u):
        u = np.asarray(u, dtype=float)
        x, y, energy, slow, phase = np.zeros((5, len(u)))
        for a, b in u.transpose(1, 2, 0):
            angle = 1.22 + ratio + 0.55 * b + (gap - 0.17) * energy
            c, s = np.cos(angle), np.sin(angle)
            decay = 0.76 + loss
            x, y = (decay * (c*x - s*y) + a,
                    decay * (s*x + c*y) + 0.5 * a*b)
            energy = 0.68 * energy + 0.32 * (x*x + y*y)
            slow = 0.48 * slow + b
            phase = 0.55 * phase + x * b - y * a
        return np.stack((1.5*x, 1.85*y, 1.9*energy, 1.5*slow, 1.8*phase), axis=1)

    return [lambda u: bench(u, rigid=True), lambda u: bench(u),
            lambda u: bench(u, relief=True), lambda u: bench(u, alternate=True),
            lambda u: resonator(u)]
