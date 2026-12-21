"""Driven optical resonator networks in a rotating frame.

One tick is a round trip. The real voltages (x, y) set two optical field
amplitudes d through crossed electro-optic modulators and interferometers.
For the complex cavity envelope z, initially dark, the split-step model is

    w = exp(-i H) z
    z' = R [w * exp(i k |w|^2)] + sqrt(I - R^2) E d

H is Hermitian (detunings and evanescent couplings in radians per tick).
The local Kerr phase is instantaneous. R is diagonal field retention and
E injects two phase-locked beams into separate ports. Unused loss ports
are dark. Both propagation steps preserve power, and max(R) < 1 bounds
the field for bounded drives. Four homodyne quadratures and a balanced
photocurrent difference are sampled after the last injection. All voltages,
amplitudes and detector gains are in normalized units. Shot noise, thermal
drift and mechanical motion are omitted.
"""

import numpy as np


# Each entry gives diagonal detunings, links (i, j, coupling), and input ports.
_LAYOUTS = (
    # Coupled dimer.
    ((0.42, -0.67), ((0, 1, 0.53),), (0, 1)),
    # Chain driven at opposite ends.
    ((-0.86, 0.18, 0.48), ((0, 1, 0.69), (1, 2, 0.45)), (0, 2)),
    # Closed triangular path.
    ((0.64, 0.24, -0.39), ((0, 1, 0.36), (1, 2, 0.61), (2, 0, 0.47)), (0, 1)),
    # Square loop with a phase shifter on the return link.
    ((-0.34, 0.83, -0.54, 0.31),
     ((0, 1, 0.52), (1, 2, 0.42), (2, 3, 0.71), (3, 0, 0.48j)), (0, 2)),
    # Three satellite rings coupled through one central resonator.
    ((0.11, -0.78, 0.56, 0.93), ((0, 1, 0.53), (0, 2, 0.67), (0, 3, 0.44)), (0, 3)),
)


def _modulator(index, rng):
    a, b, c, d = rng.uniform(0.88, 1.12, 4)
    sin, cos = np.sin, np.cos

    def drive(u):
        x, y = u[..., 0] * a, u[..., 1] * b
        if index == 0:
            p = sin(1.37*x + 0.56*c*y)
            q = sin(1.21*y - 0.43*d*x) * cos(0.84*x)
        elif index == 1:
            p = sin(1.38*y + 0.82*c*x*y)
            q = sin(-1.28*x + 0.69*d*y*y)
        elif index == 2:
            p = sin(1.04*(x - c*y)) * cos(0.71*(x + y))
            q = sin(1.12*(y + d*x)) * cos(0.54*(x - y))
        elif index == 3:
            p = sin(1.46*x) * cos(1.77*c*y) - 0.54*sin(1.16*y)
            q = sin(1.53*y) * cos(1.35*d*x) + 0.58*sin(1.27*x)
        elif index == 4:
            p = sin(1.88*c*x*y + 0.47*y)
            q = sin(1.25*x - 0.87*d*y*y)
        else:
            p = sin(1.21*y - 0.86*c*sin(1.73*x))
            q = 0.56*sin(1.67*x) + 0.32*sin(1.32*d*(y + x))
        return np.stack((p, q), axis=-1)

    return drive


def _resonator(index, rng):
    detuning, links, ports = _LAYOUTS[index]
    m = len(detuning)
    h = np.diag(detuning + rng.uniform(-0.17, 0.17, m)).astype(complex)
    for i, j, coupling in links:
        h[i, j] = coupling * rng.uniform(0.8, 1.2)
        h[j, i] = h[i, j].conjugate()
    freq, modes = np.linalg.eigh(h)
    # Row batches multiply by the transpose of the column propagation map.
    propagate = ((modes * np.exp(-1j * freq)) @ modes.conj().T).T
    retain = rng.uniform(0.71, 0.90, m)
    kerr = rng.uniform(0.08, 0.30, m)
    port = np.array(ports)
    coupling = np.sqrt(1 - retain[port]**2) * np.exp(1j*rng.uniform(-1, 1, 2))

    # Lossless output combiner. The two selected readout channels have
    # phase-quadrature taps and separate diodes for differential detection.
    combiner = np.eye(m, dtype=complex)
    for i, j, _ in links:
        theta = rng.uniform(0.27, 0.85)
        c, s = np.cos(theta), np.sin(theta)
        combiner[:, [i, j]] = combiner[:, [i, j]] @ np.array([[c, 1j*s], [1j*s, c]])
    taps = combiner[:, port] * np.exp(1j*rng.uniform(-np.pi, np.pi, 2))
    gain = rng.uniform(0.94, 1.06, 5) * np.array(
        [0.97*np.sqrt(m)] * 4 + [0.51*m]
    )

    def receive(d):
        z = np.zeros((d.shape[0], m), dtype=complex)
        for step in range(d.shape[1]):
            w = z @ propagate
            z = retain * w * np.exp(1j * kerr * np.abs(w)**2)
            z[:, port] += coupling * d[:, step]
        left, right = (z @ taps).T
        difference = np.abs(left)**2 - np.abs(right)**2
        return gain * np.column_stack(
            (left.real, left.imag, right.real, right.imag, difference)
        )

    return receive


def make(g):
    """Return nine deterministic terminal maps from (N, T, 2) to (N, 5)."""
    seeds = np.random.SeedSequence([279041, int(g)]).spawn(12)
    drives = [_modulator(i, np.random.default_rng(seeds[i])) for i in range(6)]
    receivers = [_resonator(i, np.random.default_rng(seeds[6+i])) for i in range(5)]
    rng = np.random.default_rng(seeds[11])
    angle = rng.uniform(0.57, 0.93)
    c, s = np.cos(angle), np.sin(angle)
    mix = np.array([[c, -s], [s, c]]) @ np.array([[0.84, 0.36], [0.0, 1.07]])

    def terminal(receiver, drive, transform=None):
        def evaluate(u):
            field = drive(u)
            if transform is not None:
                field = field @ transform.T
            return receiver(field)
        return evaluate

    originals = tuple(terminal(receivers[i], drives[i]) for i in range(4))
    return originals + (
        terminal(receivers[0], drives[1]),
        terminal(receivers[2], drives[3], mix),
        originals[g % 4],
        terminal(receivers[2], drives[4]),
        terminal(receivers[4], drives[5]),
    )
