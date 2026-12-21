"""Two driven mechanical modes, interchangeable actuators, and a heat exchanger."""
import numpy as np


def _actuator(index, s, t):
    """Map paired signed control settings to simultaneous dimensional loads."""
    def load(u):
        x, y = u[..., 0], u[..., 1]
        if index == 0:
            # Separate saturating voice coils on an oblique mounting plate.
            p = 1.25 * np.tanh((1.48 + .24*s)*x)
            r = 1.15 * np.tanh((1.75 + .27*t)*y)
            return p + .21*r, r - .16*p
        if index == 1:
            # Two progressive spools on a differential hydraulic circuit.
            p = np.sign(x)*np.maximum(np.abs(x) - .11 - .04*t, 0.)
            r = np.sign(y)*np.maximum(np.abs(y) - .16 + .04*s, 0.)
            p, r = p*(.92 + 1.17*np.abs(p)), r*(1.18 + .96*np.abs(r))
            return .84*p - .76*r, .72*p + .88*r
        if index == 2:
            # Torque motors with shared current limit and load-dependent gain.
            p, r = x + (.42 + .09*t)*y, y - (.49 + .08*s)*x
            scale = 2.12 / np.sqrt(1. + 1.9*p*p + 1.38*r*r)
            return scale*p, scale*r
        if index == 3:
            # Reversible propellers. Thrust is quadratic in shaft speed.
            p, r = (1.82 + .22*s)*x*np.abs(x), (1.68 - .24*t)*y*np.abs(y)
            return .34*p + .96*r, -.91*p + .32*r
        # Twin eccentric cams projecting spring preloads onto the two axes.
        p, r = (1.28 + .15*t)*x, (1.38 + .17*s)*y
        return 1.16*np.sin(p)*np.cos(.74*r), 1.25*np.sin(r + .53*p)
    return load


def _fixture(index, drive, s, t):
    """Integrate a passive two-mode fixture with two half steps per command."""
    # Generalized masses, ground springs, viscous losses, linkage and ratio.
    m, n, k, l, b, d, h, ratio = (
        (.92, 1.18, .81, 1.26, .34, .39, .58, 1.),
        (1.43, .78, 1.39, .62, .49, .29, .82, -.72),
        (.73, 1.34, 1.08, .74, .26, .43, .94, 1.16),
        (1.23, .91, .58, 1.53, .42, .32, .73, -1.24),
    )[index]
    m, n = m*(1. + .16*s), n*(1. - .14*t)
    k, l = k*(1. + .21*t), l*(1. - .18*s)
    b, d = b*(1. - .15*s), d*(1. + .17*t)
    ratio *= 1. + .12*t
    h *= 1. - .19*s
    dt = .285 + .023*s
    gap = .24 + .07*t

    def terminal(u):
        """Return two positions, two velocities and a linkage load reading."""
        p, r = drive(u)
        x = y = v = w = np.zeros(len(u), dtype=float)
        for f, g in zip(p.T, r.T):
            for _ in range(2):
                z, speed = x - ratio*y, v - ratio*w
                if index == 0:
                    # Cart pair with a progressive elastomer link.
                    spring = h*z*(1. + .84*z*z/(1. + z*z))
                    drag = .115*speed
                elif index == 1:
                    # Opposed rockers with a softening torsion bar and dashpot.
                    spring = h*(.35*z + .65*np.arctan(z))
                    drag = .09*speed + .13*np.tanh(3.*speed)
                elif index == 2:
                    # Geared shaft with backlash and a weak centering spring.
                    spring = h*(.12*z + np.sign(z)*np.maximum(np.abs(z)-gap, 0.))
                    drag = .045*speed + .095*speed*(np.abs(z) > gap)
                else:
                    # Preloaded flexure with a unilateral compression stop.
                    spring = h*(.42*z + 1.65*np.maximum(z-gap, 0.))
                    drag = .14*speed + .055*speed*np.abs(speed)
                link = spring + drag
                v = (v + dt/m*(f - k*x - link))/(1. + dt*b/m)
                w = (w + dt/n*(g - l*y + ratio*link))/(1. + dt*d/n)
                x, y = x + dt*v, y + dt*w
        # A load cell on a compliant instrumented strut spans the linkage.
        z = x - ratio*y
        return np.column_stack((1.55*x, 1.55*y, 1.36*v, 1.36*w,
                                1.22*z + .19*(v - ratio*w)))
    return terminal


def _thermal(s, t):
    """Two reversible heat pumps coupled through a finite-capacity coolant bath."""
    def terminal(u):
        """Read chamber and coolant temperatures and wall heat fluxes."""
        x = y = bath = np.zeros(len(u), dtype=float)
        for p, r in u.transpose(1, 2, 0):
            a = (.18 + .04*s)*(x - bath)
            b = (.25 - .04*t)*(y - bath)
            x, y, bath = (.88*x - a + .65*np.tanh(1.6*p),
                          .91*y - b + .54*r*(1. + .28*np.abs(r)),
                          .92*bath + .62*(a + b))
        return np.column_stack((1.48*x, 1.66*y, 3.9*bath,
                                1.77*(x - bath), 1.93*(y - bath)))
    return terminal


def make(g):
    """Build four calibrated fixtures, two swaps, a repeat, a refit and a new plant."""
    angle = np.pi*g/4.
    s, t = np.sin(angle), np.cos(angle)
    drivers = [_actuator(i, s, t) for i in range(5)]
    originals = tuple(_fixture(i, drivers[i], s, t) for i in range(4))

    def transmission(u):
        """Route both propeller loads through a nonsingular two-lever assembly."""
        p, r = drivers[3](u)
        return (.78 + .09*s)*p - .63*r, .54*p + (1.04 + .12*t)*r

    ab = _fixture(0, drivers[1], s, t)
    cd = _fixture(2, transmission, s, t)
    partial = _fixture(2, drivers[4], s, t)
    return (*originals, ab, cd, originals[g % 4], partial, _thermal(s, t))

