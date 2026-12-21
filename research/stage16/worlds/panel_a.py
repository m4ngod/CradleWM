"""A three-member vibration test stand with an eccentric force applicator.

All coordinates are in calibrated travel units. Two independent leaf-mounted
shoes (x, y) pull on a light rocking shaft. z is tangential travel at its rim.
Velocities are momenta in units of the corresponding effective mass. Each tick
is a damped kick followed by a drift. The two tie loads act back on the shaft
through signed moment arms, so routing a cable behind the rim reverses its
torque. The five pickups measure the three travels and the two shoe speeds.
The shaft's speed is invisible at reset.

The rig can be reassembled with a different pair of coil drivers. Both deliver
three generalized impulses in the same coordinates. No command goes directly
to a pickup. Moving a clamp changes the grounded spring rates. A separate
variant uses a reversing dog on the shaft. Its collar moves between two seats
when the *relative* shoe travel passes opposite thresholds. It starts in
neutral and retains its last seat inside the dead band. Each seat changes
both the preload and the active tie stiffness.
"""

import numpy as np


def _drive(angle, strength, fork):
    c, s = np.cos(angle), np.sin(angle)

    def forces(commands):
        a, b = commands.transpose(2, 1, 0)
        if fork:
            # Two opposed coils share a supply and have unequal pole gaps.
            scale = strength / (1.0 + 0.19 * (a*a + b*b))
            u = scale * (a + 0.23 * a*a)
            v = scale * (b - 0.19 * b*b)
            torque = 0.46 * (u - 0.82*v)
        else:
            u = strength * np.tanh(1.24 * a)
            v = strength * np.tanh(1.24 * b)
            torque = 0.39 * (u + 0.87*v)
        return c*u - s*v, s*u + c*v, torque

    return forces


def _stand(rates, links, retention, seats=False):
    kx, ky, kz = rates
    kl, kr, arm = links
    rx, ry, rz = retention

    def run(impulses, spin):
        left, right, turning = impulses
        zero = np.zeros(left.shape[1])
        x = y = z = vx = vy = zero
        vz = zero + spin
        collar = zero
        for fx, fy, moment in zip(left, right, turning):
            d = x - z
            e = y - arm*z
            if seats:
                gap = x - 0.73*y - 0.48*z
                collar = np.where(gap > 1.22, 1., np.where(gap < -1.22, -1., collar))
                l = kl * (1.0 + 0.60*collar) * (d - 1.85*collar)
                r = kr * (1.0 - 0.60*collar) * (e + 1.85*collar)
            else:
                # A compliant part of each tie stiffens around its neutral point.
                l = kl * (d + 0.52*np.tanh(d))
                r = kr * (e + 0.36*np.tanh(e))
            vx = rx*vx + fx - kx*x - l
            vy = ry*vy + fy - ky*y - r
            vz = rz*vz + moment - kz*z + l + arm*r
            x, y, z = x + vx, y + vy, z + vz
        return x, y, z, vx, vy

    return run


def _instrument(stand, drive, spin=0., gain=1.):
    def f(U):
        impulses = drive(np.asarray(U, dtype=np.float64))
        x, y, z, vx, vy = stand(impulses, spin)
        return np.stack((gain*x, y, 1.25*z, 1.24*vx, 1.13*vy), axis=1)

    return f


def make(g):
    rng = np.random.default_rng(74701 + int(g))

    def vary(*nominal):
        return tuple(np.array(nominal) * rng.uniform(0.91, 1.09, len(nominal)))

    skew = rng.uniform(-0.27, 0.27)
    shoe = _drive(skew, rng.uniform(1.63, 1.77), False)
    fork = _drive(skew + rng.uniform(1.28, 1.74), rng.uniform(1.85, 2.04), True)
    springs = vary(0.32, 0.66, 0.18)
    ties = vary(0.115, 0.092, 0.86)
    drag = (0.865, 0.84, 0.90)
    a = _stand(springs, ties, drag)
    b = _stand(vary(0.84, 0.28, 0.39), vary(0.18, 0.145, -0.92),
               (0.78, 0.90, 0.83))
    shifted = _stand(tuple(k*r for k, r in zip(springs, (2.35, 0.58, 1.72))), ties, drag)
    dog = _stand(vary(0.46, 0.39, 0.30), vary(0.21, 0.18, 0.96),
                 (0.85, 0.84, 0.81), seats=True)
    eccentric = _drive(skew - 0.73, 1.92, True)
    spin = rng.uniform(1.92, 2.21) * rng.choice((-1., 1.))
    gain = rng.uniform(1.87, 1.97)
    first = _instrument(a, shoe)
    second = _instrument(b, fork)
    return [first, second, _instrument(a, shoe, spin),
            _instrument(a, shoe, gain=gain), _instrument(shifted, shoe),
            _instrument(shifted, shoe, spin, gain), _instrument(dog, eccentric),
            _instrument(a, shoe) if g % 2 == 0 else _instrument(b, fork),
            _instrument(a, fork)]
