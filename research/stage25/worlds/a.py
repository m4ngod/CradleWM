"""A reversible grain dispenser and a gravity-fed irrigation manifold.

The first command meters discharge and its sign selects the left or right
outlet. The second is a spring-loaded refill lever with a closed stop at
zero. Each path starts full and stationary, with zero sensor baselines.
Readings and remaining stock are recorded after each command, including
the first. A closed outlet hides the stock completely.

S refills a hopper before the metering wheel turns. A full wheel dispenses
a fixed mass per turn until the hopper runs dry. R applies a fixed orthogonal
change of sensor coordinates to S, preserving both information and scale.
D fills a water tank at a rate proportional to headroom, then opens one of
two gravity outlets. Flow varies with the square root of water depth.

The three bits of g select capacity, inlet rate and rated discharge.
Units are normalized to one command interval. No measurement noise is added.
"""

import numpy as np


def make(g):
    """Return S, R and D, each mapping (n, T, 2) to (n, T, 5) and (n, T)."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 8:
        raise ValueError("g must be an integer from 0 to 7")
    capacity = 1.85 if g & 1 else 1.45
    inlet = 1.65 if g & 2 else 1.20
    discharge = 1.06 if g & 4 else 0.94
    axis = np.array([1., -1., 1., 1., -1.])
    remix = np.eye(5) - 2 * np.outer(axis, axis) / (axis @ axis)

    def simulate(u, water):
        u = np.asarray(u, dtype=float)
        if u.ndim != 3 or u.shape[2] != 2 or not 1 <= u.shape[1] <= 32:
            raise ValueError("expected (n, T, 2) with 1 <= T <= 32")
        drive, lever = u[..., 0], u[..., 1]
        feed = inlet * np.maximum(lever, 0.)
        request = discharge * np.abs(drive)
        stock = np.full(len(u), capacity)
        h = np.empty_like(drive)
        amount = np.empty_like(drive)
        for t in range(u.shape[1]):
            if water:
                # Exact unit-interval solutions for filling and then draining.
                ready = capacity - (capacity - stock) * np.exp(-feed[:, t] / capacity)
                drop = request[:, t] / (2 * np.sqrt(capacity))
                stock = np.maximum(np.sqrt(ready) - drop, 0.) ** 2
                # Keep a closed valve exactly closed despite sqrt roundoff.
                stock = np.where(request[:, t] == 0., ready, stock)
            else:
                ready = np.minimum(capacity, stock + feed[:, t])
                stock = np.maximum(ready - request[:, t], 0.)
            h[:, t] = stock
            amount[:, t] = ready - stock

        signed = np.sign(drive) * amount
        if water:
            # Valve position, inlet linkage, two flow meters and jet load.
            channels = (np.sin(1.4 * drive), 1.3 * lever,
                        2.5 * np.maximum(-signed, 0.), 2.5 * np.maximum(signed, 0.),
                        2.8 * signed * amount)
        else:
            # Shaft speed, lever position, torque, impact and vibration power.
            channels = (1.3 * drive, lever, .25 * drive + 1.5 * signed,
                        1.8 * amount, .4 * drive**2 + 1.6 * drive * signed)
        return np.stack(channels, axis=-1), h

    def S(u):
        return simulate(u, False)

    def R(u):
        y, h = S(u)
        return y @ remix, h

    def D(u):
        return simulate(u, True)

    return S, R, D
