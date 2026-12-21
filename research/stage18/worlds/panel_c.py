"""Sampled dual-polarization ring in a frame rotating with the laser.

Each command pair drives a coherent two-electrode modulator. Fields are
normalized to the local oscillator. Four balanced receivers read the two
quadratures of each polarization, and a diagonal analyzer reads their
interference. The receivers have finite dynamic range.
"""
import numpy as np


def make(g):
    rng = np.random.default_rng(71863 + int(g))
    draw = rng.uniform
    # Round-trip attenuation, phase and rotation of the polarization axes.
    rx, ry = draw(.89, .93), draw(.85, .90)
    px, py, axis = draw(.35, .57), draw(-.73, -.48), draw(.20, .36)
    ambient = (rx, ry, px, py, axis)
    retuned = (rx, ry, px - draw(.65, .90), py + draw(1.0, 1.4), -axis)
    echo = (.95, .93, draw(-.56, -.31), draw(.36, .55), -.18)
    separate = (draw(.85, .91), draw(.88, .94), 1.22, -1.07, 0.)
    # Complex field injected per volt on each electrode.
    va, vb = draw(1.23, 1.46), draw(1.32, 1.55)
    tilt = np.exp(1j * draw(-.32, .32))
    direct = (va, 1j * va, .88j * vb * tilt, vb * tilt)
    crossed = (1.08j * va * tilt, -.91 * va * tilt, vb, -.95j * vb)
    diagonal = (.88 * va, -.95 * va, .92j * vb, .94j * vb)
    preload = draw(.35, .54)
    cooling = draw(.94, .98)
    gain = draw(2.32, 2.56)
    channel = int(g) % 4
    # A small tap upstream of the cavity drives a bistable optical switch.
    # Both switch variants have exactly the same pump, memory and thresholds.
    retention = draw(.54, .68)
    upper = draw(.44, .52)
    lower = draw(.18, .26)
    switch_phase = np.exp(1j * draw(1.08, 1.46))
    turn = draw(.95, 1.30)
    ct, st = np.cos(turn), np.sin(turn)

    def cavity(params, drive, hot=False, amplified=False, delayed=False, switch=0):
        r1, r2, p1, p2, angle = params
        ax, ay = r1 * np.exp(1j * p1), r2 * np.exp(1j * p2)
        c, s = np.cos(angle), np.sin(angle)
        a, b, d, e = drive

        def f(U):
            U = np.asarray(U, dtype=float)
            n, steps, _ = U.shape
            x = y = np.zeros(n, dtype=complex)
            old_x = old_y = x
            heat = preload if hot else 0.
            if switch:
                pump = np.zeros(n)
                on = np.zeros(n, dtype=bool)
            for k in range(steps):
                u, v = U[:, k, 0], U[:, k, 1]
                if delayed:
                    # Split return, with a second path one period longer.
                    x, old_x = .70 * x + .30 * old_x, x
                    y, old_y = .70 * y + .30 * old_y, y
                xx, yy = ax * (c * x - s * y), ay * (s * x + c * y)
                if hot:
                    # Residual heating at reset changes the refractive index.
                    # No change to the cooling law or empty optical fields.
                    phase = np.exp(1j * heat)
                    xx, yy = phase * xx, phase * yy
                    heat *= cooling
                if switch:
                    pump = retention * pump + (1 - retention) * (u + .51 * v)**2
                    on = (pump > upper) | (on & (pump >= lower))
                    if switch == 1:  # Switch a birefringent plate into the path.
                        xx = np.where(on, switch_phase * xx, xx)
                        yy = np.where(on, switch_phase.conjugate() * yy, yy)
                    else:  # The same switch inserts a polarization rotator.
                        xx, yy = (np.where(on, ct * xx - st * yy, xx),
                                  np.where(on, st * xx + ct * yy, yy))
                x, y = xx + a * u + b * v, yy + d * u + e * v
            sig = np.column_stack((x.real, x.imag, y.real, y.imag,
                                   (x * y.conjugate()).real / 1.75))
            out = 8. * np.tanh(sig / 8.)
            if amplified:
                out[:, channel] *= gain
            return out

        return f

    A = cavity(ambient, direct)
    B = cavity(echo, crossed, delayed=True)
    return [A, B, cavity(ambient, direct, hot=True),
            cavity(ambient, direct, amplified=True), cavity(retuned, direct),
            cavity(retuned, direct, hot=True, amplified=True),
            cavity(ambient, direct, switch=1), cavity(separate, diagonal),
            A if g % 2 == 0 else B, cavity(ambient, crossed),
            cavity(ambient, direct, switch=2)]
