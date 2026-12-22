"""Displacement-controlled granular shear cell under constant normal load.

The platen moves in two in-plane directions. Five directional load pickups
measure the restoring traction (positive sign for the required drive force).
The packing has a preferred slip direction and an elastic load-bearing frame.
An aligned grain-contact branch carries part of the small-strain stiffness.

0: bonded contacts.  1: tangential springs in series with Coulomb sliders.
2: reversible contacts with a force plateau and immediate recentering.
The trace is signed travel taken up outside the contact springs, in units
of commanded displacement. For sliders this travel persists on unloading.
"""

import numpy as np


# Fabric azimuth (degrees), yield displacement, contact stiffness, and
# longitudinal and transverse frame stiffness in normalized units.
_PACKINGS = (
    (  9, .57, .43, 1.16, 1.37),
    ( 37, .47, .61, 1.01, 1.48),
    ( 66, .40, .92,  .88, 1.31),
    ( 84, .49, .74, 1.04, 1.55),
    (108, .60, .52, 1.13, 1.43),
    (134, .38, .98,  .79, 1.29),
    (151, .53, .68,  .95, 1.51),
    (169, .42, .83,  .97, 1.36),
)


def make(j, mode):
    """Build one fixture. Each call to simulate starts at virgin loading."""
    if j not in range(len(_PACKINGS)) or mode not in (0, 1, 2):
        raise ValueError("Expected setting 0..7 and mode 0..2")
    angle, limit, contact, parallel, transverse = _PACKINGS[j]
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    relative = np.deg2rad([0., 34., 79., 113., 148.]) - theta
    along, across = np.cos(relative), np.sin(relative)

    def simulate(u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 3 or u.shape[-1] != 2:
            raise ValueError("Expected commands of shape (n, T, 2)")
        x = c * u[..., 0] + s * u[..., 1]
        z = c * u[..., 1] - s * u[..., 0]
        # The projection of the entire small square is below every limit.
        travel = np.zeros_like(x)
        if mode == 1:
            # Minimum slip that keeps the spring force inside its friction
            # bound. Static friction retains the previous slip when feasible.
            last = np.zeros(x.shape[0])
            for t in range(x.shape[1]):
                last = np.clip(last, x[:, t] - limit, x[:, t] + limit)
                travel[:, t] = last
        elif mode == 2:
            travel = x - np.clip(x, -limit, limit)
        force = (parallel + contact) * x - contact * travel
        y = force[..., None] * along + (transverse * z)[..., None] * across
        return y, travel

    return simulate
