"""Fluid bike rentals with a shared check-in and release terminal."""

import numpy as np


# Docks, initial fill, return bias, gate rate, changeover loss, patience.
_SETTINGS = (
    (9., .47,  .02, 3.40, .24, .78),
    (8., .58, -.07, 3.65, .31, .83),
    (11., .42, .08, 3.30, .18, .73),
    (10., .53, .05, 3.75, .28, .75),
    (8., .45, -.03, 3.25, .21, .81),
    (10., .59, -.09, 3.50, .16, .72),
    (9., .41,  .04, 3.60, .29, .85),
    (11., .51, -.01, 3.35, .26, .80),
)


def make(g):
    """Return the dedicated, shared, alternate, remixed and unrelated maps."""
    docks, fill, bias, rate, loss, patience = _SETTINGS[g]
    fleet = docks + 6.
    k = np.arange(5)
    mix = np.sqrt(.4) * np.cos(np.pi / 5 * k[:, None] * (k + .5))
    mix[0] /= np.sqrt(2.)
    mix = np.roll(mix, g % 5, axis=1)

    def station(x, policy):
        n = len(x)
        parked = np.full(n, docks * fill)
        curb = np.zeros(n)
        riders = np.zeros(n)
        in_meter = np.zeros(n)
        out_meter = np.zeros(n)
        inbound = np.full(n, fill <= .5)
        for a, b in x.transpose(1, 2, 0):
            # Bikes in circulation are the residual fleet. An impatient
            # returner rejoins circulation, still in possession of the bike.
            street = np.maximum(0., fleet - parked - curb)
            curb = .84 * curb + np.minimum(street, (.12 + .87 * (1 + a)**2) * (1 + bias))
            riders = patience * riders + (.12 + .87 * (1 + b)**2) * (1 - bias)

            if policy == "dedicated":
                # Two independent lanes with fixed throughput.
                ret = np.minimum(np.minimum(curb, docks - parked), .50 * rate)
                rent = np.minimum(np.minimum(riders, parked + ret), .50 * rate)
            else:
                if policy == "balance":
                    # Queue imbalance and free docks determine the first lane.
                    # Inside a dead band the previous assignment persists.
                    need = curb - riders + .55 * (.5 * docks - parked)
                    first = np.where(np.abs(need) < .67, inbound, need > 0.)
                else:
                    # Clear the curb first whenever a returner is present.
                    first = (curb >= .5) & (parked < docks)
                budget = rate * (1. - loss * (first != inbound))
                inbound = first

                # The second lane gets unused time and the bikes or empty
                # docks made available by the first lane in the same tick.
                r0 = np.where(first, np.minimum(curb, docks - parked), 0.)
                p0 = np.where(first, 0., np.minimum(riders, parked))
                ret = np.minimum(np.minimum(curb, docks - parked + p0),
                                 np.maximum(0., budget - p0))
                rent = np.minimum(np.minimum(riders, parked + r0),
                                  np.maximum(0., budget - r0))

            parked = np.clip(parked + ret - rent, 0., docks)
            curb -= ret
            riders -= rent
            in_meter = .38 * in_meter + .62 * ret
            out_meter = .38 * out_meter + .62 * rent

        return np.stack((
            1.9 * np.tanh((parked / docks - .5) / .28),
            2.0 * np.tanh((curb - .8) / 1.5),
            2.0 * np.tanh((riders - .8) / 1.5),
            1.9 * np.tanh((in_meter - 1.35) / .75),
            1.9 * np.tanh((out_meter - 1.35) / .75),
        ), axis=1)

    def A(x):
        return station(x, "dedicated")

    def C(x):
        return station(x, "balance")

    def D(x):
        return station(x, "curb")

    def R(x):
        return np.einsum("ij,bj->bi", mix, C(x))

    def N(x):
        # Two coupled spring carts with a saturating coupling spring.
        p, q, v, w = np.zeros((4, len(x)))
        for a, b in x.transpose(1, 2, 0):
            link = .19 * np.tanh(q - p)
            v = (.71 + .12 * fill) * v - (.38 + bias) * p + link + a
            w = (.81 - .25 * loss) * w - (.53 - bias) * q - link + b
            p = p + v
            q = q + w
        energy = .5 * (v*v + w*w + .4*p*p + .5*q*q)
        return 1.7 * np.tanh(np.stack((p, q, v, w, energy - 1.4), axis=1))

    return [A, C, D, R, N]
