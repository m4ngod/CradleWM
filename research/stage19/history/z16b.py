"""A synthetic, dimensionless fluid rig with a two-lobe bladder and a pilot line.

Each tick represents a pump stroke. The actions are two signed shaft commands.
The pump head maps them into a common volume injection x and a differential
injection y. The bladder state is mean pressure c and half-difference d.
A preloaded pilot accumulator h has no gauge. Two dead-ended side taps z and
r follow local pressure with finite response time. The five zeroed gauges
measure the two lobes, the pressure drop and the two side taps. All of these
are deviations around a pressurized operating point.

One manifold uses a differential pilot with a replaceable equalization
cartridge. The second has the pilot on the supply and returns flow from the
side taps. A third has a bistable wall jet. A delayed pressure difference
switches jet attachment at distinct thresholds and redirects the inlet.
These are invented reduced-order stroke balances, not calibrated hardware.
"""
import numpy as np


def make(g):
    phase = (int(g) + 0.25) * (np.pi / 4)
    a, b = np.cos(phase), np.sin(phase)
    sx, sy = 1 + .065*a, 1 + .03*b

    def straight(u, v):
        return (sx*(1.24*u + .24*v + .19*u*v),
                sy*(1.16*v - .22*u + .14*(u*u - v*v)))

    def crossed(u, v):
        return (sy*(1.13*v - .74*u - .21*v*abs(u)),
                sx*(-1.1*u - .64*v + .22*u*v))

    def jet(u, v):
        return sx*(1.15*u - .3*v), sy*(1.1*v + .36*u)

    def build(pump, manifold, preload=0., gain=1., relief=0.):
        def f(U):
            U = np.asarray(U, dtype=float)
            n = len(U)
            c = d = z = r = np.zeros(n)
            h = np.full(n, preload)
            side = 1.
            x, y = pump(U[:, :, 0], U[:, :, 1])
            for i in range(U.shape[1]):
                p, q = x[:, i], y[:, i]
                if manifold == 0:
                    # Relief vents both lobes and equalizes their pressures.
                    vent = relief*(.56 + .44*np.tanh(c*c + d*d))
                    C = (.81 + .025*b - .52*vent)*c + p - .055*d
                    D = (.80 - .02*a - vent)*d + q + .26*h + .035*c
                    h = .943*h - .105*d
                elif manifold == 1:
                    C = (.62 + .03*a)*c + p + .44*h - .16*r
                    D = (.57 + .04*b)*d + q + .35*z - .2*c
                    h = .88*h - .43*c
                else:
                    # Pilot senses a low-pass version of the jet deflection.
                    h = .56*h + .44*(d - .32*z)
                    side = np.where(h > .57 + .07*b, 1.,
                                    np.where(h < -.53 + .08*a, -1., side))
                    C = .69*c + .82*p + side*(.57*q - .27*d)
                    D = .74*d + .81*q - side*(.61*p + .24*r)
                c = C / (1 + .038*abs(C))
                d = D / (1 + .045*abs(D))
                z = .54*z + .46*(c + .36*d)
                r = .65*r + .35*(d - .55*c)
            return np.column_stack((1.22*(c+d), 1.22*(c-d), gain*1.32*d,
                                    2.04*z, 2.60*r))
        return f

    delta = (1.7 + .15*a) * (1 if b > 0 else -1)
    k = 2.37
    leak = .23
    return [
        build(straight, 0),
        build(crossed, 1),
        build(straight, 0, preload=delta),
        build(straight, 0, gain=k),
        build(straight, 0, relief=leak),
        build(straight, 0, preload=delta, gain=k, relief=leak),
        build(jet, 2),
        build(straight, 0) if g % 2 == 0 else build(crossed, 1),
        build(crossed, 0),
    ]
