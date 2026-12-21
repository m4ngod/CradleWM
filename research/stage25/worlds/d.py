"""A pulsed thermal sorbent bed.

Each step meters a gas dose, then heats the bed. Vacant sites bind gas
less readily at high power. Crowding weakens binding, so a loaded bed
can give a burst of vapor at a lower heater setting. The only memory
is the occupied fraction of sites. Each path starts with a clean bed.
"""

import numpy as np


def make(g):
    """Choose sticking efficiency, purge strength and heat threshold by bit."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 8:
        raise ValueError("g must be an integer in [0, 7]")
    g = int(g)
    sticking = 0.85 if g & 1 else 0.55
    strength = 0.84 if g & 2 else 0.58
    threshold = 0.80 if g & 4 else 0.63

    def S(u):
        """Map (paths, steps, 2) drives to five sensors and post-step occupancy."""
        u = np.asarray(u, dtype=np.float64)
        if u.ndim != 3 or u.shape[2] != 2 or not 1 <= u.shape[1] <= 32:
            raise ValueError("expected (n, T, 2) commands with 1 <= T <= 32")
        n, steps, _ = u.shape
        y = np.empty((n, steps, 5), dtype=np.float64)
        h = np.empty((n, steps), dtype=np.float64)
        occupied = np.zeros(n, dtype=np.float64)
        for t in range(steps):
            dose = 0.54 + 0.46 * u[:, t, 0]
            power = 0.5 + 0.5 * u[:, t, 1]
            uptake = sticking * dose * (1.0 - 0.5 * power**2) * (1.0 - occupied)
            loaded = occupied + uptake

            onset = threshold - 0.19 * (loaded - 0.5)
            pulse = 0.5 + 0.5 * np.tanh(8.0 * (power - onset))
            vapor = loaded * (0.012 + strength * pulse)
            occupied = loaded - vapor
            h[:, t] = occupied

            # Bypass flow, optical absorption, reaction heat, heater
            # temperature and feed pressure drop, in instrument units.
            y[:, t, 0] = 3.7 * (dose - uptake - 0.40)
            y[:, t, 1] = 3.0 * (-np.expm1(-4.0 * vapor) - 0.31)
            y[:, t, 2] = 4.8 * (uptake - 0.8 * vapor - 0.03)
            y[:, t, 3] = 1.8 * u[:, t, 1] + 2.1 * (0.14 - vapor)
            y[:, t, 4] = 3.6 * (dose**2 + 0.65 * uptake - 0.48)
        return y, h

    return S


if __name__ == "__main__":
    rng = np.random.default_rng(872)
    u = rng.uniform(-1.0, 1.0, size=(12, 32, 2))
    for design in range(8):
        simulate = make(design)
        y, h = simulate(u)
        assert y.shape == (12, 32, 5) and h.shape == (12, 32)
        assert y.dtype == h.dtype == np.float64
        assert np.isfinite(y).all() and ((h >= 0.0) & (h <= 1.0)).all()
        for length in (1, 8, 17, 31):
            yp, hp = simulate(u[:, :length])
            np.testing.assert_array_equal(yp, y[:, :length])
            np.testing.assert_array_equal(hp, h[:, :length])
        # Isolating paths and rerunning after other calls must preserve resets.
        for i in (0, 7, 11):
            yr, hr = simulate(u[i : i + 1])
            np.testing.assert_allclose(yr[0], y[i], rtol=0, atol=1e-14)
            np.testing.assert_allclose(hr[0], h[i], rtol=0, atol=1e-14)
        yr, hr = simulate(u)
        np.testing.assert_array_equal(yr, y)
        np.testing.assert_array_equal(hr, h)
    print("Validation passed for all eight designs.")
