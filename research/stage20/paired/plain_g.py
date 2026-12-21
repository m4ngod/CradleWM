"""Normalized circuit benches with interchangeable two-channel drive electronics."""

import numpy as np


def make(g):
    """Build a reproducible set of terminal probes for one component tolerance group."""
    h = g / 7.0
    k = ((5 * g + 2) % 8) / 7.0
    m = ((3 * g + 1) % 8) / 7.0
    tanh = np.tanh

    def push_pull(x, y):
        """Differential amplifiers with crossover distortion and shared rail sag."""
        p, q = x + (.32 + .36 * h) * y, y - (.64 - .28 * k) * x
        sag = 1.7 / (1 + .21 * (p * p + q * q))
        return sag * (p - .13 * tanh(5 * p)), sag * (q - .12 * tanh(6 * q))

    def rectifier(x, y):
        """Unequal forward/reverse paths and a current-limited auxiliary winding."""
        p = y - (.35 + .37 * m) * x
        return (1.24 * tanh(1.55 * p) + .44 * np.abs(p),
                1.52 * tanh(-1.35 * x + (.45 + .55 * h) * x * y + .26 * y))

    def modulators(x, y):
        """A pair of amplitude modulators with quadrature feedthrough."""
        return (1.46 * np.sin((1.33 + .67 * k) * x) * (1 - .53 * y) - .24 * y,
                1.32 * np.sin(1.65 * y + (.6 + .47 * m) * x) + .38 * x * x)

    def current_steering(x, y):
        """Current mirrors with smooth steering and finite compliance."""
        p, q = x - y, x + y
        steer = tanh((1.1 + h) * p)
        return (1.42 * tanh(-1.3 * q) * (1 + .41 * steer),
                1.38 * steer / (1 + (.25 + .48 * m) * q * q) - .28 * q)

    def shaper(x, y):
        """Soft dead zone followed by a nonlinear load-dependent bias."""
        p, q = y + .25 * x, x - (.2 + .32 * h) * y
        return (1.8 * p * np.abs(p) / (.5 + p * p) + .43 * x * y,
                1.7 * q / (1 + .9 * q * q) - (.38 + .45 * k) * np.abs(p))

    def mixed(x, y):
        """A nonsingular transformer network after the steering stage."""
        p, q = current_steering(x, y)
        return (.65 + .16 * k) * p + .75 * q, -.61 * p + (.84 + .21 * h) * q

    def resonator(p, q, zero):
        """Series tank with saturating core, shunt clamp and winding heating."""
        flux = v = heat = i = clamp = zero
        dt = .40 + .2 * h
        for e, j in zip(p, q):
            flux = flux + dt * (e - v - (.31 + .16 * k + .12 * heat) * i)
            i = flux * (1 + .36 * tanh(flux)**2)
            clamp = np.maximum(v - (.74 + .36 * m), 0) + .58 * np.minimum(v + 1.1, 0)
            v = v + dt * (i + .76 * j - .21 * v - .78 * clamp)
            heat = .86 * heat + .14 * i * i
        return 2 * i, 2 * v, 1.7 * (i - v), 4.7 * clamp, 2.5 * heat

    def ladder(p, q, zero):
        """Three RC nodes with a rectifying link and dielectric absorption."""
        a = b = c = slow = link = zero
        for e, j in zip(p, q):
            dv = a - b
            link = .14 * dv + (.37 + .18 * k) * np.maximum(dv - .12, 0)
            shunt = (.31 + .16 * h) * (b - c)
            a = a + .67 * (e - .77 * a - link)
            b = b + .52 * (link - shunt - .12 * b)
            c = c + .58 * (j + shunt - .68 * c - .22 * (c - slow))
            slow = slow + (.08 + .13 * m) * (c - slow)
        return 1.25 * a, 2.5 * b, 1.45 * c, 2.7 * link, 2.2 * (slow - b)

    def transformer(p, q, zero):
        """Coupled lossy windings with remanence and a shorted eddy-current loop."""
        f = s = rem = eddy = i = j = zero
        turns = .59 + .37 * k
        for e, v in zip(p, q):
            core = f + turns * s
            rem = rem + (.16 + .12 * h) * (tanh(2.2 * core + .95 * rem) - rem)
            field = .56 * core + .32 * (core - rem) + .23 * (core - eddy)
            eddy = eddy + .37 * (core - eddy)
            i, j = .62 * f + field, .69 * s + turns * field
            f = f + .53 * (e - (.51 + .23 * m) * i)
            s = s + .47 * (v - .68 * j - .22 * tanh(3 * j))
        return 1.42 * f, 1.7 * s, 1.48 * (f + turns * s - eddy), 1.95 * rem, 1.25 * (i - j)

    def pump(p, q, zero):
        """Two-phase flying capacitor, leaky output reservoir and gate memory."""
        flying = out = gate = ripple = charge = zero
        for t, (e, v) in enumerate(zip(p, q)):
            gate = .54 * gate + .46 * tanh(1.8 * v)
            if t % 2 == 0:
                charge = (.72 + .15 * gate) * (e - flying)
                flying = .96 * flying + charge
                out = (.88 + .06 * h) * out + .19 * v
            else:
                gap = flying + (.46 + .31 * k) * e - out
                charge = (.46 + .11 * gate) * (gap - .13 * tanh(5 * gap))
                flying = .94 * flying - charge
                out = .89 * out + (.59 + .27 * m) * charge + .21 * v
            ripple = .59 * ripple + .41 * np.abs(charge)
        return 1.45 * flying, 2.05 * out, 2.15 * gate, 1.32 * charge, 1.6 * ripple

    def piezo(p, q, zero):
        """A piezoelectric cantilever with dry friction and a resistive readout."""
        pos = speed = volt = force = zero
        for e, j in zip(p, q):
            force = e - (.59 + .33 * m) * pos - .36 * speed - .21 * tanh(9 * speed) - .49 * volt
            speed = speed + .48 * force
            pos = pos + .48 * speed
            volt = (.71 + .18 * h) * volt + .29 * speed + .38 * j
        return 1.35 * pos, 1.55 * speed, 1.6 * volt, .8 * force, 1.2 * (pos - volt)

    def transducer(x, y):
        return 1.55 * tanh(1.4 * y + .5 * x), 1.35 * tanh(x - y * y + .2 * x * y)

    def bench(receiver, driver):
        def terminal(u):
            """Return five final probe readings after a cold start for each row."""
            x, y = np.asarray(u, dtype=float).transpose(2, 1, 0)
            p, q = driver(x, y)
            return np.stack(receiver(p, q, np.zeros(x.shape[1])), axis=1)
        return terminal

    a = bench(resonator, push_pull)
    b = bench(ladder, rectifier)
    c = bench(transformer, modulators)
    d = bench(pump, current_steering)
    return (a, b, c, d, bench(resonator, rectifier), bench(transformer, current_steering),
            (a, b, c, d)[g % 4], bench(transformer, shaper), bench(piezo, transducer))
