"""Intermittent loads on a vibration harvester and an irrigation tank.

Commands are signed drive speed and a positive-only pulse duration. A
rectifier (or check valves) accepts either drive direction. Each interval
has storage loss, collection up to capacity, then a commanded discharge.
The sole state is stored energy or water volume in units of capacity.
Each path starts 40% full, with zero instrument readings before actuation.
Readings integrate activity during the interval, never the remaining stock.
"""

import numpy as np


def make(g):
    """Return the original device, an orthogonal sensor remix, and the tank.

    Three binary design choices set collection gain, load rating and
    retention per interval. Only the final array of each pair exposes state.
    """
    gain = 0.32 if g & 1 else 0.24
    rating = 0.56 if g & 2 else 0.46
    retention = 0.99 if g & 4 else 0.91

    def S(u):
        # A matched generator collects energy proportional to speed squared.
        # A regulated flash draws constant power until its capacitor empties.
        n, steps, _ = u.shape
        y = np.empty((n, steps, 5))
        h = np.empty((n, steps))
        reserve = np.full(n, 0.4)
        for t in range(steps):
            speed, pulse = u[:, t].T
            start = retention * reserve
            collected = np.minimum(1.0 - start, gain * speed**2)
            full = start + collected
            draw = np.minimum(full, rating * np.maximum(pulse, 0.0))
            reserve = full - draw
            # Integrate efficiency 0.42 + 0.48 E over energy drawn.
            # Capacitor charge transferred is proportional to the voltage drop.
            light = draw * (0.42 + 0.24 * (full + reserve))
            transfer = np.sqrt(full) - np.sqrt(reserve)
            y[:, t] = np.stack((1.6 * speed, 5 * collected, 3 * draw,
                                6 * light, 3 * transfer), axis=1)
            h[:, t] = reserve
        return y, h

    # This reflection is its own inverse, preserving even isotropic noise.
    v = np.array([1., -1., 1., 1., -1.])
    mix = np.eye(5) - 2 * np.outer(v, v) / (v @ v)

    def R(u):
        y, h = S(u)
        return y @ mix, h

    def D(u):
        # A displacement pump fills a uniform tank linearly in drive speed.
        # Under gravity, outflow scales as sqrt(head), so sqrt(volume)
        # decreases linearly while the valve is open (Torricelli's law).
        n, steps, _ = u.shape
        y = np.empty((n, steps, 5))
        h = np.empty((n, steps))
        reserve = np.full(n, 0.4)
        for t in range(steps):
            speed, pulse = u[:, t].T
            start = retention * reserve
            fill = np.minimum(1.0 - start, 0.65 * gain * np.abs(speed))
            full = start + fill
            drop = 1.27 * rating * np.maximum(pulse, 0.0)
            root = np.sqrt(full)
            end = np.maximum(0.0, root - drop)
            reserve = np.where(drop > 0.0, end**2, full)
            # Drive power proxy, pump work against lift and tank head,
            # discharge volume, jet impulse and jet energy (scaled units).
            work = fill * (0.24 + 0.5 * (start + full))
            out = full - reserve
            impulse = full * root - reserve * end
            energy = out * (full + reserve)
            y[:, t] = np.stack((1.9 * speed**2, 10 * work, 3 * out,
                                5 * impulse, 4 * energy), axis=1)
            h[:, t] = reserve
        return y, h

    return S, R, D
