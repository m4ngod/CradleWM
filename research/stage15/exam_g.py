"""Four sampled linear plants. The five probes observe one physical output."""
import numpy as np


def _mode(r, angle):
    c, s = r*np.cos(angle), r*np.sin(angle)
    return np.array([[c, s], [-s, c]])


def _plant(rng, A, altered, B, C):
    C = np.asarray(C, dtype=float)
    # Calibrate actuator units once, using only the nominal impulse response.
    h = np.array([C @ np.linalg.matrix_power(A, k) @ B for k in range(8)])
    B = np.asarray(B) * (rng.uniform(1.65, 1.9)*np.sqrt(3) / np.linalg.norm(h))
    # Store energy only in unmeasured coordinates.
    v = C @ np.linalg.matrix_power(A, 8)
    v[C != 0] = 0
    x0 = rng.choice([-1., 1.])*rng.uniform(1.0, 1.35)*v/(v @ v)
    offsets = rng.uniform(-6., 6., 5)
    gains = rng.uniform(.83, 1.42, 5)*rng.permutation([-1., -1., 1., 1., 1.])
    j = rng.integers(5)
    new_gains = gains.copy()
    new_gains[j] = -np.sign(gains[j])*rng.uniform(1.18, 1.58)

    def simulator(U, law=False, state=False, sensor=False):
        U = np.asarray(U, dtype=float)
        n, t, _ = U.shape
        M = altered if law else A
        x = np.zeros((n, C.size))
        if state:
            x[:] = x0
        for k in range(t):
            x = x @ M.T + U[:, k] @ B.T
        return offsets + (x @ C)[:, None]*(new_gains if sensor else gains)

    return simulator


def make(g):
    rng = np.random.default_rng(71402 + int(g))
    u = rng.uniform
    plants = []

    # Displacement and scaled velocity of a damped flexure.
    r, w = u(.895, .935), u(.51, .626)
    A = _mode(r, w)
    L = _mode(r, w + u(.36, .49))
    B = [[u(.18,.34), u(-.27,-.12)], [1., u(.57,.93)]]
    plants.append(("Damped flexure", _plant(rng, A, L, B, [1, 0])))

    # Adjacent thermal masses. Change the contact conductance.
    a, b = u(.076,.115), u(.04,.085)
    def thermal(k):
        return np.array([[1-a-k, k], [k, 1-b-k]])
    A, L = thermal(u(.15,.21)), thermal(u(.074,.082))
    B = [[u(.018,.065), u(-.1,-.04)], [1., u(.63,.97)]]
    plants.append(("Thermal contact", _plant(rng, A, L, B, [1, 0])))

    # Solute concentration in three stirred tanks, indexed downstream first.
    loss = u(.048, .079)
    def cascade(q):
        return (1-loss-q)*np.eye(3) + q*np.eye(3, k=1)
    A, L = cascade(u(.26,.34)), cascade(u(.151,.171))
    B = [[0., 0.], [u(.075,.16), u(-.42,-.29)], [1., u(.38,.7)]]
    plants.append(("Mixing cascade", _plant(rng, A, L, B, [1, 0, 0])))

    # Two bending modes, with probes at the same point on the beam.
    r, w, s, z = u(.9,.936), u(.19,.286), u(.84,.91), u(.84,1.17)
    def beam(f):
        M = np.zeros((4,4))
        M[:2,:2] = _mode(r, w*f)
        M[2:,2:] = _mode(s, z*f)
        return M
    A, L = beam(1.), beam(u(1.68,1.93))
    B = [[0., 0.], [1., u(.45,.74)], [0., 0.], [u(.36,.66), -1.]]
    plants.append(("Two-mode beam", _plant(rng, A, L, B, [1, 0, 1, 0])))
    return plants
