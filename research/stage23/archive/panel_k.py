"""Reset experiments for electrical stores. Time and circuit units are normalized."""

import numpy as np


def make(g):
    """Build the five instruments at one of eight fixed component settings."""
    a, b, c = (2 * ((g >> j) & 1) - 1 for j in range(3))

    def initial(u):
        u = np.asarray(u, dtype=np.float64)
        return np.zeros(u.shape[0]), u.transpose(1, 2, 0)

    def linear(u):
        # A leaky capacitor with independent source and sink currents.
        v, steps = initial(u)
        x = y = v
        for x, y in steps:
            v = (.72 + .03*a)*v + (.70 + .04*b)*x - (.45 + .025*c)*y
        return np.stack((1.4*v, 1.7*x, 1.7*y, 1.7*(v-x), v-y), axis=1)

    exchange = .19 + .025*a
    recovery = .18 + .025*b
    capacitance = exchange / recovery
    drive = .88 + .055*c
    cooling = .74 + .025*a

    def absorption(u):
        # The two capacitors exchange charge before the load is connected.
        # The slow branch is isolated during the discharge pulse.
        v, steps = initial(u)
        p = pulse = heat = v
        for x, y in steps:
            charged = v + drive*x
            difference = charged - p
            before = charged - exchange*difference
            p = p + recovery*difference
            fraction = .075 + (.60 + .04*b)*(.5 + .5*y)**2
            pulse = fraction*before
            v = before - pulse
            # The load receives exactly the energy lost during the pulse.
            heat = cooling*heat + .5*pulse*(before + v)
        energy = .5*(v*v + capacitance*p*p)
        return 2.3*v, 2.9*p, 5.3*pulse, 4.8*energy, 5.0*heat

    def direct(u):
        return np.stack(absorption(u), axis=1)

    def bridge(u):
        # Different bridge wiring and polarities, with the same total gain.
        v, p, pulse, energy, heat = absorption(u)
        return np.stack((.8*energy - .6*heat, .6*energy + .8*heat,
                         -.6*v - .8*pulse, .8*v - .6*pulse, -p), axis=1)

    def resonator(u):
        # A pulse excites a damped LC circuit. The second input sets dwell time.
        v, steps = initial(u)
        i = x = v
        decay = .86 + .02*a
        for x, y in steps:
            v = v + (.78 + .04*b)*x
            phase = .91 + .08*a + (.48 + .04*c)*y
            co, si = np.cos(phase), np.sin(phase)
            v, i = decay*(v*co - i*si), decay*(v*si + i*co)
        return np.stack((2.1*v, 1.8*i, 4*v*i, 1.9*(v*v-i*i), 1.7*x), axis=1)

    def rectifier(u):
        # Two diode peak detectors on the common and differential input modes.
        high, steps = initial(u)
        low = x = high
        for x, y in steps:
            high = np.maximum((.80 + .03*a)*high, (.60 + .035*c)*(x+y))
            low = np.maximum((.84 + .03*b)*low, (.60 - .035*c)*(x-y))
        return np.stack((4.4*high, 4.4*low, 2.9*(high-low),
                         3.2*(high*high + low*low), 1.7*x), axis=1)

    return [linear, direct, resonator, bridge, rectifier]
