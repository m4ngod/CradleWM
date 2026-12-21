"""Three acoustic cavities with leaky coupling and two driven diaphragms.

Each mode has a pressure and a flow quadrature, in energy-normalized units.
Lossless propagation rotates these pairs and the coupling ports exchange
waves by real orthogonal rotations. A wall lining attenuates each round trip.
Five saturating pickups leave the last flow quadrature unobserved on reset.
"""

import numpy as np


def _propagator(angles, a, b, retention):
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    ports = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])
    ports = np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]]) @ ports
    c, s = np.diag(np.cos(angles)), np.diag(np.sin(angles))
    return retention * np.block([[c, s], [-s, c]]) @ np.kron(np.eye(2), ports)


def make(g):
    z = (g - 3.5) / 3.5
    h = np.sin(2.4 * g + 0.2)
    angles = np.array([0.57 + 0.13*z, 1.32 + 0.17*h, 2.09 - 0.19*z])
    a, b = 0.37 + 0.08*h, -0.41 + 0.1*z
    base = _propagator(angles, a, b, 0.964 + 0.008*h)
    other = _propagator(angles * [1.71, 1.33, 0.68], -a, b, 0.925)
    retuned = _propagator(angles * [1.38, 0.65, 1.20], a, -b, 0.95)
    source = np.array([[1, -0.28, 0.73, 0., 0., 0.],
                       [0.19, 1, -0.67, 0., 0., 0.]])
    index = (2 * g + 1) % 5
    preload = (3.8 + 0.28*h) * (-1 if g % 2 else 1)

    def build(transition, rotated=False, loaded=False, boosted=False, snap=False):
        # Changing the diaphragm orientation affects only how commands enter.
        phi = 0.36*z + (1.58 + 0.23*h if rotated else 0.)
        co, si = np.cos(phi), np.sin(phi)
        inject = np.array([[co, -si], [si, co]]) @ source
        gain = np.full(5, 6.0)
        if boosted:
            gain[index] *= 2.15

        def run(U):
            U = np.asarray(U, dtype=float)
            state = np.zeros((len(U), 6))
            if loaded:
                state[:, 5] = preload
            if snap:
                opened = np.zeros(len(U), dtype=bool)
            for drive in U.swapaxes(0, 1):
                state = (np.einsum('ni,ij->nj', state, transition)
                         + np.einsum('ni,ij->nj', drive, inject))
                if snap:
                    # Bistable reed with distinct opening and closing pressures.
                    # Trapped gas stiffens with amplitude. This phase shift and
                    # the reed's polarity flip both preserve wave energy.
                    dp = state[:, 0] - state[:, 2]
                    opened = dp > np.where(opened, -0.34 + 0.08*z, 0.39 + 0.1*h)
                    p, q = state[:, :3], state[:, 3:]
                    phase = (0.85 + 0.13*z)*(p*p + q*q) + 1.55*opened[:, None]
                    c, s = np.cos(phase), np.sin(phase)
                    state = np.concatenate((c*p + s*q, c*q - s*p), axis=1)
                    state[opened, 1::3] *= -1
            return gain * np.tanh(0.27 * state[:, :5])

        return run

    A = build(base)
    B = build(other, rotated=True)
    return [A, B, build(base, loaded=True), build(base, boosted=True),
            build(retuned), build(retuned, loaded=True, boosted=True),
            build(base, snap=True), A if g % 2 == 0 else B, build(base, rotated=True)]
