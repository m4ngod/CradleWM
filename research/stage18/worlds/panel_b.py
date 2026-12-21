"""Two-port hydraulic bench. Pressures are relative to a fixed bias supply.

The inlet regulators source or sink fluid. Each pressure increment is the
net flow into a compliant volume over a sample interval. The return gauge
has its own capillary and measures a weighted mixture of the two ports.
"""
import numpy as np


def make(g):
    """Build eleven configurations of one bench with fixed part tolerances."""
    rng = np.random.default_rng(410892 + int(g))
    stroke = rng.uniform(4.75, 5.15)
    inlet = rng.uniform(.435, .48)
    bridge = rng.uniform(.072, .112)
    offset = rng.uniform(1.9, 2.35) * (-1 if g % 3 == 1 else 1)
    decay = rng.uniform(.91, .947)
    trim = rng.uniform(.09, .23)
    crack = rng.uniform(.36, .58)
    mix = rng.uniform(.64, .78)
    gains = rng.uniform(.96, 1.04, size=5) * [1., 1., .72, .88, 1.47]

    def build(law, drive, precharge=0., calibration=1., rate=1., reverse=False):
        scales = gains.copy()
        scales[3] *= calibration
        fill = inlet * rate
        exchange = bridge * rate

        def readout(U):
            U = np.asarray(U, dtype=float)
            n, steps, _ = U.shape
            u, v = U.transpose(2, 1, 0)
            # A pair of proportional regulators, a cross-plumbed differential
            # pair, a diverting spool, or independent rectified pump heads.
            if drive == 0:
                left = stroke * np.tanh(1.57*u + trim*v)
                right = stroke * np.tanh(1.48*v - trim*u)
            elif drive == 1:
                left = stroke * np.tanh(1.61*v - .8*u)
                right = stroke * np.tanh(-1.42*u - .91*v)
            elif drive == 2:
                left = stroke * np.tanh(1.52*u - .48*v)
                right = stroke * np.tanh(1.6*v + .55*u)
            else:
                left = stroke * (2*np.abs(u + trim*v) - .92)
                right = stroke * (2*np.abs(v - trim*u) - .92)

            p, q, gauge = np.zeros((3, n))
            if law == 0:
                # A slowly bleeding pilot accumulator loads opposing regulator
                # springs. Its precharge is invisible to the resting probes.
                pilot = precharge
                for x, y in zip(left, right):
                    flux = exchange * (p - q)
                    p, q = (p + fill*(x + pilot - p) - flux,
                            q + fill*(y - pilot - q) + flux)
                    pilot *= decay
                    gauge += .39 * (mix*p + (1-mix)*q - gauge)
            elif law == 1:
                # Series inlet chambers delay delivery. A check valve passes
                # fluid only from the high side of the left line to the right.
                a = b = np.zeros(n)
                for x, y in zip(left, right):
                    flux = 2.4*bridge * np.maximum(p - q - crack, 0.)
                    p, q = p + .67*(a - p) - flux, q + .61*(b - q) + flux
                    a, b = .38*a + .62*x, .43*b + .57*y
                    gauge += .47 * (mix*p + (1-mix)*q - gauge)
            elif law == 2:
                # A filtered differential pilot trips a bistable spool. Both
                # plumbing variants share the complete pilot and latch law.
                pilot = np.zeros(n)
                latched = np.zeros(n, dtype=bool)
                for i in range(steps):
                    pilot = .64*pilot + .36*(u[i] - v[i])
                    latched = (pilot > crack*.72) | (latched & (pilot >= -crack))
                    # The standard spool crosses deliveries on trip. The
                    # alternative reverses both servo polarities on trip.
                    x = np.where(latched, -left[i] if reverse else right[i], left[i])
                    y = np.where(latched, -right[i] if reverse else left[i], right[i])
                    flux = bridge * (p - q)
                    p, q = p + .49*(x - p) - flux, q + .49*(y - q) + flux
                    gauge += .42 * (mix*p + (1-mix)*q - gauge)
            else:
                # Quick-fill/slow-release metering in two isolated branches.
                for x, y in zip(left, right):
                    p += np.where(x > p, .71, .24) * (x - p)
                    q += np.where(y > q, .63, .31) * (y - q)
                    gauge += .52 * (mix*p + (1-mix)*q - gauge)
            return np.column_stack((p, q, p+q, p-q, gauge)) * scales

        return readout

    a = build(0, 0)
    b = build(1, 1)
    # Changing the main chamber compliance scales all its flows together.
    return [a, b, build(0, 0, precharge=offset),
            build(0, 0, calibration=1.85), build(0, 0, rate=.64),
            build(0, 0, offset, 1.85, .64), build(2, 2), build(3, 3),
            b if g % 2 else a, build(0, 1), build(2, 2, reverse=True)]
