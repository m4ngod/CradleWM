"""Pumped storage in a constant-section header tank.

The sole state is the fraction of usable water depth, also the normalized
static head. The pump runs against that head and stalls at full depth. The
turbine draws through an adjustable valve whose flow falls to zero as the
tank empties. A small bypass continuously bleeds water back to the sump.
Bits 0, 1 and 2 select pump capacity, valve size and bypass conductance.
All rates are fractions of tank volume per sampling interval.
"""

import numpy as np


def make(g):
    """Return a reset-on-call simulator for hardware configuration g."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 8:
        raise ValueError("g must be an integer from 0 to 7")
    pump = 0.290 if g & 1 else 0.215
    valve = 0.285 if g & 2 else 0.210
    bleed = 0.046 if g & 4 else 0.008

    def S(u):
        """Return five calibrated readings and the post-step depth per path."""
        u = np.asarray(u, dtype=np.float64)
        if u.ndim != 3 or u.shape[2] != 2 or not 1 <= u.shape[1] <= 32:
            raise ValueError("expected (n, T, 2) with 1 <= T <= 32")
        n, steps, _ = u.shape
        y = np.empty((n, steps, 5), dtype=np.float64)
        h = np.empty((n, steps), dtype=np.float64)
        level = np.full(n, 0.50, dtype=np.float64)
        opening = (u + 1.0) * 0.5
        duty = opening * (0.5 + 0.5 * opening)

        for t in range(steps):
            # Complementary quadratic flow curves give smooth saturation.
            # Inflow <= 2*pump*(1-level), total draw <= (2*valve+bleed)*level,
            # so the physical interval is invariant for all allowed commands.
            fill = pump * duty[:, t, 0] * (1.0 - level * level)
            draw = valve * duty[:, t, 1] * level * (2.0 - level)
            change = fill - draw - bleed * level
            head = level + 0.5 * change
            level = level + change
            h[:, t] = level

            # Flow meters, electrical input with a fixed lift, generated
            # power, and a nonlinear manifold gauge affected by flow losses.
            gauge = head + 0.25 * fill - 0.20 * draw
            y[:, t, 0] = (fill - 0.082) / 0.060
            y[:, t, 1] = (draw - 0.082) / 0.056
            y[:, t, 2] = (fill * (0.25 + head) - 0.052) / 0.046
            y[:, t, 3] = (draw * head - 0.037) / 0.030
            y[:, t, 4] = (gauge * gauge - 0.24) / 0.10
        return y, h

    return S


if __name__ == "__main__":
    rng = np.random.default_rng(29541)
    paths = rng.uniform(-1.0, 1.0, (12, 32, 2))
    paths[:4] = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])[:, None]
    paths[:, 7] = 0.0
    for setting in range(8):
        simulate = make(setting)
        observations, state = simulate(paths)
        assert observations.shape == (12, 32, 5) and state.shape == (12, 32)
        assert observations.dtype == state.dtype == np.float64
        assert np.isfinite(observations).all()
        assert ((0.0 <= state) & (state <= 1.0)).all()
        assert state[1, 0] > state[0, 0] > state[2, 0]
        assert np.linalg.norm(observations[1, 7] - observations[2, 7]) > 1.0
        for length in (1, 8, 19, 32):
            yp, hp = simulate(paths[:, :length])
            np.testing.assert_array_equal(yp, observations[:, :length])
            np.testing.assert_array_equal(hp, state[:, :length])
        for i in range(len(paths)):
            yi, hi = simulate(paths[i:i + 1])
            np.testing.assert_array_equal(yi[0], observations[i])
            np.testing.assert_array_equal(hi[0], state[i])
    print("Validation passed for all configurations.")
