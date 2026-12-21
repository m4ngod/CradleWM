"""Synthetic detector panel. Readouts are noiseless at the end of each path."""

import numpy as np


def make(g):
    """Build one parameter group of five resettable instruments."""
    rng = np.random.default_rng(451906 + int(g))
    photo, bias = rng.uniform(.54, .72), rng.uniform(.42, .60)
    leak, fill = rng.uniform(.115, .165), rng.uniform(.60, .76)
    field, slope = rng.uniform(.29, .43), rng.uniform(.12, .22)
    knee = rng.uniform(.33, .43)
    damping, angle = rng.uniform(.70, .81), rng.uniform(.86, 1.17)
    c, s = damping * np.cos(angle), damping * np.sin(angle)

    def instrument(mode):
        def observe(u):
            u = np.asarray(u, dtype=float)
            p, q, up, down, last = np.zeros((5, len(u)))
            if mode == 4:
                # A separate two-axis damped resonator with a nonlinear pick-up.
                for a, b in u.transpose(1, 2, 0):
                    p, q = c*p - s*q + b, s*p + c*q - a
                return np.column_stack((1.1*q, -1.1*p, np.sin(1.4*p - q),
                                        .81*(p + q), 1.2*np.tanh(p*q)))

            # The same pre-exposure before each run sets the readout zero.
            precharge = .68
            up.fill(precharge)
            down.fill(precharge)
            for a, b in u.transpose(1, 2, 0):
                drive = a + slope*b*(1 + .5*a)
                p = p + photo*(drive - p)
                q = q + bias*(b - q)
                if mode == 0:
                    continue

                # Opposite changes of potential load different finite trap banks.
                # Available sites recover by thermal leakage between exposures.
                jump = drive - last
                last = drive
                up = (1 - leak)*up
                down = (1 - leak)*down
                up += (1 - up)*np.clip(fill*jump*(1 + field*b), 0, 1)
                down += (1 - down)*np.clip(-fill*jump*(1 - field*b), 0, 1)
                if mode == 2:
                    # In this device, high field in darkness drains stored charge.
                    drain = np.clip(3*(-a - knee), 0, 1)*np.clip(3*(b - knee), 0, 1)
                    up *= 1 - .91*drain
                    down *= 1 - .73*drain

            if mode == 0:
                return np.column_stack((2.3*p, 2.7*q, 1.7*(p + q), 1.9*(p - q),
                                        1.6*np.tanh(1.7*p + q)))

            diff, total = up - down, up + down - 2*precharge
            y = np.column_stack((2.4*p + 1.2*diff, 2.7*q + 1.5*total,
                                 4.5*diff - .45*q, 3.6*total + .4*p,
                                 1.8*(p - q) + 1.05*diff))
            if mode == 3:
                # A different wiring harness mixes channels before amplification.
                y = (y - .4*y.sum(axis=1, keepdims=True))[:, [3, 2, 4, 0, 1]]
                y *= np.array([-.87, 1.18, -.95, -1.12, .84])
            return y
        return observe

    return [instrument(i) for i in range(5)]
