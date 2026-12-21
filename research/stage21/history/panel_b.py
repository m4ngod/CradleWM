"""Resettable experiments with two normalized commands and five terminal probes."""

import numpy as np


def make(g):
    # Offsets around a steady feed. A deviation of -1 denotes clean carrier gas.
    r = (g - 3.5) / 3.5
    s = (g % 3 - 1) * 0.065
    t = 0.055 if g % 2 else -0.055

    def ports(u, cross):
        a, b = u[..., 0], u[..., 1]
        if cross:
            # An opposed pair of cams runs a premixer and a concentrate valve.
            return (np.tanh(1.38 * b - 0.53 * a + 0.17 * a * b),
                    np.tanh(-1.30 * a - 0.48 * b - 0.13 * b * b))
        return a * (0.93 + 0.07 * b), b * (0.91 - 0.09 * a)

    def train(kind=0, cross=False, preload=False, recal=False):
        # Feed replacement, intercell exchange and sorption fractions, then
        # bed exchange rates, outlet turnover and first cell's outlet share.
        fx, fy, dx, dy, ax, ay, bx, by, flow, split = (
            (0.48, 0.38, 0.08, 0.07, 0.23, 0.25, 0.11, 0.08, 0.70, 0.49),
            (0.25, 0.55, 0.25, 0.04, 0.13, 0.22, 0.18, 0.25, 0.46, 0.74),
            (0.21, 0.57, 0.13, 0.05, 0.42, 0.10, 0.04, 0.32, 0.87, 0.27),
        )[kind]
        fx *= 1 + 0.08 * r
        fy *= 1 + s
        ax *= 1 + t
        ay *= 1 - t
        bx *= 1 - 0.18 * r
        by *= 1 + 0.18 * r
        split += 0.04 * r
        flow *= 1 - s
        gain = 5.3 if recal else 9.6

        def measure(u):
            feeds = ports(u.transpose(1, 0, 2), cross)
            x = y = z = window = diff = np.zeros(len(u))
            # Only the solid phases change during bed preconditioning.
            h = x + (0.88 if preload else 0.0)
            k = y - (0.81 if preload else 0.0)
            for a, b in zip(*feeds):
                # Gas and sorbent exchange the same flux at different capacities.
                x, y, h, k = (
                    x + fx * (a - x) + dx * (y - x) + ax * (h - x),
                    y + fy * (b - y) + dy * (x - y) + ay * (k - y),
                    h + bx * (x - h), k + by * (y - k))
                z = z + flow * (split * x + (1 - split) * y - z)
                window = 0.59 * window + 0.41 * z
                diff = 0.43 * diff + 0.57 * (x - y)
            return np.column_stack((5.75 * x, 5.4 * y, gain * z,
                                    10.5 * window, 5.1 * diff))

        return measure

    def cartridge(reverse):
        # A pilot sorbent samples the feed independently of the working beds.
        # It trips a bistable diverter after breakthrough. The pilot's long
        # tail shifts the return threshold even at the same instantaneous feed.
        def measure(u):
            x = y = tube = left = right = pilot = tail = np.zeros(len(u))
            gate = np.zeros(len(u), dtype=bool)
            for a, b in u.transpose(1, 2, 0):
                inlet = np.tanh(1.17 * a + 0.31 * b)
                purge = np.tanh(1.24 * b - 0.23 * a)
                pilot = (0.46 + s) * pilot + (0.54 - s) * inlet
                tail = 0.82 * tail + 0.18 * pilot
                signal = pilot - 0.63 * tail + 0.16 * purge
                gate = np.where(gate, signal > -0.19 + t, signal > 0.21 + t)
                # Swapping the linkage reverses the selected bed and, on
                # the second machine, directs its exhaust into the purge line.
                sel = ~gate if reverse else gate
                fast = np.where(sel, 0.64, 0.26) + 0.03 * r
                slow = np.where(sel, 0.26, 0.64) - 0.03 * r
                p = np.where(sel, inlet, purge)
                q = np.where(sel, purge, inlet)
                hx = np.where(sel, 0.16, 0.39)
                hy = np.where(sel, 0.39, 0.16)
                x, y, left, right = (
                    x + fast * (p - x) + hx * (left - x),
                    y + slow * (q - y) + hy * (right - y),
                    left + 0.52 * hx * (x - left),
                    right + 0.52 * hy * (y - right))
                out = np.where(gate, x, y)
                tube = 0.45 * tube + 0.55 * out
            return np.column_stack((4.5 * x, 4.5 * y, 6.2 * tube,
                                    11.0 * left, 11.0 * right))

        return measure

    def balance(u):
        # Disturbance source: displacement and velocity pickups on a pair of
        # spring-coupled sample pans with a slow optical differential probe.
        x = y = vx = vy = phot = np.zeros(len(u))
        for a, b in u.transpose(1, 2, 0):
            vx = (0.62 + s) * vx - (0.47 + t) * x + 0.15 * (y - x) + 0.55 * a
            vy = 0.69 * vy - (0.66 - t) * y + 0.12 * (x - y) + 0.49 * b
            x, y = x + vx, y + vy
            phot = 0.60 * phot + 0.40 * (x - y)
        return np.column_stack((2.5 * x, 2.7 * y, 3.1 * vx, 3.2 * vy, 2.6 * phot))

    a, b = train(), train(1, True)
    return (a, b, train(preload=True), train(recal=True), train(2),
            train(2, preload=True, recal=True), cartridge(False), balance,
            b if g % 2 else a, train(cross=True), cartridge(True))
