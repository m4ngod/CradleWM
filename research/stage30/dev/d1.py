"""Two resistive drives feeding a bridge rectifier and a bleed resistor.

Voltages are in V, resistances in kOhm, currents in mA, and the sample
interval is 1 ms. Each row selects drive resistances, bridge series resistance,
bleed resistance, and reservoir capacitance (uF). The bridge has a constant
1.10 V two-diode drop. Mode 0 opens the bridge, mode 1 connects the reservoir,
and mode 2 removes only the capacitor. The returned state is reservoir voltage.
"""

import numpy as np


_PARTS = (
    (1.22, 0.84, 2.40, 0.72, 4.7),
    (0.75, 1.40, 1.80, 0.82, 3.3),
    (1.36, 0.68, 1.32, 0.75, 5.6),
    (0.91, 1.10, 0.98, 0.91, 3.9),
    (1.05, 0.91, 0.68, 0.82, 4.7),
    (0.68, 1.50, 0.43, 1.00, 2.7),
    (1.47, 0.75, 0.25, 0.91, 3.3),
    (0.82, 1.00, 0.12, 1.10, 3.9),
)


def make(j, mode):
    if j not in range(8) or mode not in (0, 1, 2):
        raise ValueError("Expected setting 0..7 and mode 0..2")
    ra, rb, rs, rl, cap = _PARTS[j]
    # A 3.3 kOhm shunt is always present. Reduce the drives to a
    # Thevenin source before solving the bridge's conducting region.
    rth = 1.0 / (1.0 / ra + 1.0 / rb + 1.0 / 3.3)
    gc = cap if mode == 1 else 0.0
    rp = 1.0 / (gc + 1.0 / rl)
    decay = gc * rp
    total = rth + rs + rp

    def simulate(u):
        u = np.asarray(u, dtype=np.float64)
        if u.ndim != 3 or u.shape[-1] != 2:
            raise ValueError("Expected commands of shape (n, T, 2)")
        a = 4.0 * u[..., 0]
        b = -4.0 * u[..., 1]
        voc = rth * (a / ra + b / rb)
        z = np.zeros_like(voc)
        current = np.zeros_like(voc)
        if mode:
            # Backward Euler gives an unloaded voltage decay*z_prev.
            # A conducting bridge adds rp*i to that voltage. Reverse
            # current is blocked, so the load can discharge only via rl.
            headroom = np.abs(voc) - 1.10
            prev = np.zeros(len(u))
            for t in range(u.shape[1]):
                unloaded = decay * prev
                rectified = np.maximum(headroom[:, t] - unloaded, 0.0) / total
                current[:, t] = np.sign(voc[:, t]) * rectified
                prev = unloaded + rp * rectified
                z[:, t] = prev

        v = voc - rth * current
        # Buffered voltage tap, two current sense amplifiers, and
        # two summing amplifiers monitoring drive and load voltages.
        y = np.stack((
            0.72 * v,
            0.57 * (a - v) / ra,
            0.57 * (b - v) / rb,
            0.36 * (a - b) + 0.84 * z,
            0.35 * (a + b) - 0.75 * current + 1.55 * z,
        ), axis=-1)
        return y, z

    return simulate