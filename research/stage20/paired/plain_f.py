"""Heat-exchanger test rigs with unobserved thermal storage and variable mass flow.

All temperatures, flows and pressures are deviations from a nominal steady
state. One command sample represents one integration interval.
"""

import numpy as np


def make(g):
    """Return four rigs, two transplants, a repeat, a new actuator and a shaker."""
    if g not in range(8):
        raise ValueError("Expected a group in 0..7")
    s = (2 * g - 7) / 7
    k = 0.80 + 0.055 * ((5 * g + 2) % 8)  # exchanger conductance
    h = 0.81 + 0.052 * ((3 * g + 1) % 8)  # inverse wall heat capacity
    leak = 0.035 + 0.008 * ((7 * g + 3) % 8)
    rate = 1 + 0.20 * s
    th = np.tanh

    def drive(index, x, y):
        """Convert actuator positions into heat input and pump demand."""
        if index == 0:
            return 1.28 * th(rate * x + .31*y), y * (.74 + .44*abs(y)) - .17*x
        if index == 1:
            return y * (1.25 - .30*x*x) + .24*x, -1.20*th(k*x - .37*y)
        if index == 2:
            return np.sin(1.23*x - .73*y), (.82*y + .66*x)*(1 + .22*s*y)
        if index == 3:
            return -.92*x - .53*y + .39*x*y, 1.18*th(h*y - .57*x + .21*x*x)
        return (1.33*th(.92*y - .85*x) + .14*y*y,
                -.72*x - .83*y + .30*np.sin(2.7*x*y))

    def rig(kind, actuator, mix=False):
        def terminal(u):
            """Integrate from equilibrium and read five sensors at the last sample."""
            z = np.zeros(u.shape[0], dtype=float)
            p = r = w = v = j = f = z
            for t in range(u.shape[1]):
                q, m = drive(actuator, u[:, t, 0], u[:, t, 1])
                if mix:
                    q, m = .80*q + .56*m, -.62*q + .91*m
                # The impeller lags its command. Throughput stays strictly positive.
                f = f + (.47 + .09*s)*(m - f)
                flow = 1 + .54*th(1.45*f)
                if kind == 0:
                    # Two well mixed streams exchange heat through a massive plate.
                    hot = .23*k*flow**.6*(p - w)
                    cold = .19*k*(w - r)
                    p, w, r = (p + .42*q - .26*flow*p - hot,
                               w + h*(hot - cold - leak*w),
                               r + cold - .21*r + .14*f)
                elif kind == 1:
                    # Counterflow with two axial cells and a common insulated shell.
                    left = .21*k*(p - v)
                    right = .21*k*(j - r)
                    adv = .31*flow
                    p, j, r, v, w = (
                        p + adv*(1.55*q - p) - left,
                        j + adv*(p - j) - right - .13*(j - w),
                        r - .28*r + right - .16*f,
                        v + .28*(r - v) + left - .10*(v - w),
                        w + h*(.13*(j - w) + .10*(v - w) - leak*w))
                elif kind == 2:
                    # A phase-change buffer flattens the temperature near melting.
                    # w denotes enthalpy and v denotes a slowly flushed side pocket.
                    wall = w - .72*th(1.1*w)
                    hot = .28*k*(p - wall)
                    cold = .23*flow*(wall - r)
                    p, w, r, v = (
                        p + .48*q - .18*p - hot,
                        w + h*(hot - cold - leak*wall),
                        r + cold + .19*f - .16*flow*r + .14*(v - r),
                        v + .085*(r - v) - leak*v)
                else:
                    # A jacket returns some of its outlet through two delay volumes.
                    hot = .23*k*(p - w)
                    cold = .24*(w - r)
                    loss = leak*w*(1 + .72*abs(w))
                    p, w, r, v, j = (
                        p + .39*q + .26*flow*(j - p) - hot,
                        w + h*(hot - cold - loss),
                        r + cold - .24*r - .17*f,
                        v + .48*flow*(p - v),
                        j + .37*flow*(v - j) - .19*j)
            # Differential pressure is proportional to squared mass flow.
            dp = (1 + .54*th(1.45*f))**2 - 1
            if kind == 0:
                out = 3*p, 6*r, 2.7*(p-r), 4*(p-w), 1.3*dp
            elif kind == 1:
                out = 5*j, 5*v, 2.9*(p-v), 3.6*(j-r), 1.4*dp
            elif kind == 2:
                out = 2.7*p, 5*r, 2.4*(p-r), 4*(r-v), 1.3*dp
            else:
                out = 3*p, 6*r, 3.5*(p-j), 4*(w-r), 1.35*dp
            return np.stack(out, axis=1)
        return terminal

    def shaker(u):
        """An independent two-mass spring fixture with nonlinear forcing."""
        x = y = vx = vy = np.zeros(u.shape[0], dtype=float)
        for t in range(u.shape[1]):
            a, b = u[:, t, 0], u[:, t, 1]
            force = .21*k*(x-y)
            vx = .78*vx - .32*rate*x - force + .38*np.sin(1.64*a)
            vy = .84*vy - .21*h*y + force + .41*th(b + .38*a*b)
            x, y = x + vx, y + vy
        return np.stack((1.55*x, 1.65*y, 2.2*vx, 2.5*vy, 1.48*(x-y)), axis=1)

    a, b, c, d = (rig(i, i) for i in range(4))
    return (a, b, c, d, rig(0, 1), rig(2, 3, False), (a,b,c,d)[g % 4],
            rig(2, 4), shaker)
