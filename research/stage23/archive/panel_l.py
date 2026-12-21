"""Deterministic terminal measurements for a family of five instruments."""

import numpy as np


def make(g):
    """Construct five stateless batch functions with fixed instrument settings."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 8:
        raise ValueError("expected an integer in [0, 7]")
    p, q, r = (1 if g & mask else -1 for mask in (1, 2, 4))

    rest = .24 + .012 * p
    incoming = .213 + .010 * q
    outgoing = .212 + .010 * r
    fraction = .79 + .065 * p * q
    capacity = .92 + .08 * q * r
    start = capacity * (.50 + .045 * p * r)

    def filters(u):
        x = y = np.zeros(len(u))
        for a, b in u.transpose(1, 2, 0):
            x = (.51 + .046 * p) * x + a
            y = (.64 + .052 * q) * y + b
        return 1.43*x, 1.32*y, x+y, x-y, (.58 + .03*r)*x + 1.23*y

    def conveyor(u):
        # The middle compartment passes a fraction of its contents per tick.
        # At reset all three compartments sustain the nominal flow.
        inlet = tip = shipped = np.full(len(u), rest)
        belt = np.full(len(u), rest / fraction)
        stock = np.full(len(u), start)
        for a, b in u.transpose(1, 2, 0):
            # The bin can dispatch fresh arrivals immediately. Any surplus
            # over its capacity after dispatch is diverted from the system.
            available = stock + tip
            shipped = np.minimum(available, rest + outgoing*b)
            stock = np.minimum(capacity, available - shipped)
            transfer = fraction * belt
            tip, belt, inlet = transfer, belt - transfer + inlet, rest + incoming*a
        return (8*(inlet-rest), 8*(belt-rest/fraction), 12*(tip-rest),
                3.6*(stock-start), 8*(shipped-rest))

    def gauges(u):
        a, b, c, d, e = conveyor(u)
        return (.90*a + .38*b, .82*b - .58*c, .84*c + .39*d,
                .92*d + .47*e, .94*e - .31*a)

    def pickups(u):
        a, b, c, d, e = conveyor(u)
        return (.79*d - .58*c, -.90*e - .42*a, -.87*b + .48*e,
                .83*a - .54*c, .61*d + .77*b)

    def gimbal(u):
        # Cross-axis torque excites a damped suspension with a hardening spring.
        x = y = v = w = np.zeros(len(u))
        for a, b in u.transpose(1, 2, 0):
            torque = (.21 + .025*q) * (1 + .45*b)
            kx = .52 + .07 * np.minimum(1., x*x)
            ky = .63 + .08 * np.minimum(1., y*y)
            v, w = ((.69 + .03*p)*v - torque*w - kx*x + .69*a,
                    (.68 + .03*r)*w + torque*v - ky*y + .72*b)
            x, y = x+v, y+w
        return 1.26*x, 1.28*y, 1.67*v, 1.63*w, .93*(x-y)

    def sliders(u):
        # Dry friction leaves a band of positions in which the slider sticks.
        x = y = h = s = t = np.zeros(len(u))
        for a, b in u.transpose(1, 2, 0):
            s = a + (.27 + .03*p)*b
            t = b - (.31 + .04*q)*a
            x = np.clip(x, s-.47, s+.47)
            y = np.clip(y, t-.38, t+.38)
            h = (.73 + .05*r)*h + (s-x)*(t-y)
        return 2.83*x, 2.45*y, 2.62*(s-x), 3.1*(t-y), 5.35*h

    def instrument(measure):
        def read(u):
            u = np.asarray(u, dtype=np.float64)
            if u.ndim != 3 or u.shape[2] != 2:
                raise ValueError("expected (batch, time, 2)")
            return np.column_stack(measure(u))
        return read

    return [instrument(f) for f in (filters, gauges, gimbal, pickups, sliders)]
