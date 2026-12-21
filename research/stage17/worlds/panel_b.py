"""Two-zone hydronic plant, in temperature deviations from a balanced reset.

The five thermistors sit on two parallel supply loops, two air handlers and
a common return. A large, uninstrumented water tank also exchanges heat with
the handlers. Each tick is a lumped heat balance with an ambient loss term.
"""

import numpy as np


def make(g):
    # The sites differ in valve orientation, loop sizes, and thermal losses.
    site = (g - 3.5) / 3.5
    hand = 1 if g % 2 == 0 else -1
    tap = (3 * g + 1) % 5
    high = 1.04 + 0.10 * site
    low = 0.92 - 0.08 * site
    leak = 0.048 + 0.015 * ((5 * g) % 8) / 7

    def plant(other=False, charged=False, recal=False, slow=False,
              reverse=False, frost=False):
        # A different circulation topology puts a bypass on both handlers,
        # reduces the water flow, and lowers the thermal mass of the return.
        flow, bypass, ret = (0.20, 0.18, 0.52) if other else (0.40, 0.04, 0.44)
        dt = 0.43 + 0.06 * site if slow else 1.0
        preload = hand * (2.6 + 0.4 * site) if charged else 0.0

        def run(U):
            n = U.shape[0]
            a = b = c = d = r = np.zeros(n, dtype=float)
            tank = np.full(n, preload)
            if frost:
                ice = np.zeros(n)
                purge = np.zeros(n, dtype=bool)
            for u, v in np.asarray(U, dtype=float).transpose(1, 2, 0):
                # Mixing valve in the second installation swaps the circuits
                # and reverses the action of one of the two servos.
                if reverse:
                    left = -hand * v + 0.29 * u
                    right = hand * u + 0.22 * v
                else:
                    left = u + hand * 0.16 * v
                    right = v - hand * 0.12 * u
                if frost:
                    # A reversible heat pump builds ice when the evaporator
                    # is cold. Defrost latches until the latent load clears.
                    # Reverse-cycle operation reroutes heat between loops.
                    ice = np.maximum(0.0, ice + np.where(
                        purge, -0.47 - 0.12 * v, 0.17 - 0.53 * left - 0.12 * a))
                    purge = np.where(purge, ice > 0.07, ice > 0.78 + 0.14 * site)
                    left, right = (np.where(purge, 0.83 - right, left),
                                   np.where(purge, -0.83 - left, right))
                # Simultaneous Euler update. The coil, air, return and tank
                # have different effective heat capacities.
                da = 2.26 * high * left + 0.15 * r + 0.08 * tank - (0.38 + leak) * a
                db = 2.32 * low * right + 0.15 * r + 0.08 * tank - (0.35 + leak) * b
                dc = flow * (a - c) + bypass * (b - c) + 0.10 * (tank - c) - leak * c
                dd = flow * (b - d) + bypass * (a - d) + 0.10 * (tank - d) - leak * d
                dr = ret * (0.5 * (c + d) - r) + 0.05 * (tank - r) - leak * r
                ds = 0.013 * (c + d - 2 * tank) + 0.012 * (r - tank) - 0.007 * tank
                a, b, c, d, r, tank = (a + dt * da, b + dt * db, c + dt * dc,
                                      d + dt * dd, r + dt * dr, tank + dt * ds)
            y = np.column_stack((a, b, 1.52 * c, 1.53 * d, 2.48 * r))
            if recal:
                y[:, tap] *= 2.13
            return y

        return run

    base = plant()
    second = plant(other=True, reverse=True)
    return [base, second, plant(charged=True), plant(recal=True),
            plant(slow=True), plant(charged=True, recal=True, slow=True),
            plant(frost=True), base if g % 2 == 0 else second, plant(reverse=True)]
