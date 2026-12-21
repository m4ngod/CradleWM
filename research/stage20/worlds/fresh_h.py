"""Synthetic hydraulic experiments. All coordinates are deviations from equilibrium."""

import numpy as np


def make(g):
    """Build four hydraulic loads, three refits, a repeat and a vibrating reed."""
    rng = np.random.default_rng(59313 + g)
    k, r, h, m, p, j, w, e, z = rng.uniform(.78, 1.22, 9)
    tan = np.tanh

    def pilot(x, y):
        return tan(1.65*k*x + .37*y), tan(1.7*r*y - .48*x)

    def poppets(x, y):
        def gap(s):
            return np.sign(s)*np.maximum(abs(s) - .11*h, 0.)**.62
        return gap(y - .34*x)*(1 + .28*x), gap(-x - .24*y)*(1 - .3*y)

    def pump(x, y):
        return (x + .65*y)*(.72 + .46*m*x*x), (x - .72*y)*(.68 + .45*p*y*y)

    def flapper(x, y):
        return np.sin(1.56*j*x)*(.84 - .52*y), np.sin(1.74*w*y + .38*x*y)*(.86 + .43*x)

    def bypass(x, y):
        return tan(1.8*y + .7*x*y), tan(1.5*x - .83*y*y + .28*y)

    def manifold(x, y):
        f, s = flapper(x, y)
        return .68*f + .76*z*s, -.73*e*f + .81*s

    def chambers(a, b, q, l, v, f, s):
        """Two compliant tanks exchange fluid through an inertial check valve."""
        l = .71*l + .29*tan(2*(a - b))
        q = .68*q + .33*k*(a - b)*(.88 + .48*l) - .08*q*abs(q)
        v = .83*v + .17*(a + b)
        a = .79*a + .46*f - .23*q - .04*v
        b = .74*b + .48*s + .24*q - .06*v
        return a, b, q, l, v

    def turbine(a, b, q, l, v, f, s):
        """Opposed jets turn a rotor, with delayed governor and return pressure."""
        a = .51*a + .63*f - .13*v
        b = .45*b + .7*s + .09*v
        q = .85*q + .32*r*(a*abs(a) - b*abs(b))/(1 + .45*abs(l)) - .08*q*abs(q)
        l = .79*l + .21*q
        v = .67*v + .27*(a + b) + .21*tan(q)
        return a, b, q, l, v

    def ram(a, b, q, l, v, f, s):
        """Double-acting cylinder with spring, seal friction and gas accumulator."""
        a = .72*a + .55*f - .26*q
        b = .8*b + .4*s + .23*q - .11*v
        q = .84*q + .34*m*(a - b) - .24*l - .09*tan(4*q) - .15*tan(l**3)
        l = l + .44*q
        v = .88*v + .19*p*b - .06*v*abs(v)
        return a, b, q, l, v

    def vortex(a, b, q, l, v, f, s):
        """Swirl deflects two inlet streams and leaves a slowly relaxing wake."""
        angle = .59*j*tan(q) + .21*tan(v)
        c, t = np.cos(angle), np.sin(angle)
        a, b = .75*(a*c - b*t) + .46*f, .75*(a*t + b*c) + .46*s
        q = .68*q + .43*tan(1.5*(f*b - s*a) + .61*(a - b)) + .11*l
        l = .87*l + .19*w*q
        v = .71*v + .33*tan(a*b + .44*(a + b))
        return a, b, q, l, v

    def reed(a, b, q, l, v, f, s):
        """Two flexural modes coupled by a soft contact and a relaxing mount."""
        force = .29*tan((a - q)**3)
        b = .8*b - .38*z*a - force + .63*f
        l = .72*l - .81*e*q + force + .55*s - .1*v
        return a + .56*b, b, q + .64*l, l, .8*v + .25*(a + q)

    def receiver(step, gains):
        """Share the same sensor calibration across all driver replacements."""
        scale = 1.47*np.asarray(gains)*rng.uniform(.88, 1.12, 5)

        def fit(driver):
            def terminal(u):
                state = (np.zeros(len(u)),)*5
                fs, ss = driver(u[..., 0], u[..., 1])
                for f, s in zip(fs.T, ss.T):
                    state = step(*state, f, s)
                return np.stack(state, axis=1)*scale
            return terminal
        return fit

    tanks = receiver(chambers, (2, 2, 2, 2, 2))
    cylinder = receiver(ram, (2, 2, 2, 1.4, 2.4))
    a = tanks(pilot)
    b = receiver(turbine, (1.5, 1.5, 2, 2.4, 2))(poppets)
    c = cylinder(pump)
    d = receiver(vortex, (1.6, 1.6, 2.3, 3.1, 2.7))(flapper)
    novel = receiver(reed, (1.1, 1.3, 1.7, 1.5, 1.9))(
        lambda x, y: (np.sin(2*x + .3*y), y - .5*x))
    return a, b, c, d, tanks(poppets), cylinder(manifold), (a, b, c, d)[g % 4], cylinder(bypass), novel
