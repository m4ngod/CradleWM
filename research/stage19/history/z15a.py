"""Four deterministic controlled devices with redundant terminal readouts."""

import numpy as np


def _spin(rng):
    # An RF pulse tips a magnetization vector, then a detuned field causes
    # precession. The altered field includes a longitudinal self-interaction.
    tip = rng.uniform(.65, 1.05)
    sweep = rng.uniform(.52, .84)
    bias = rng.uniform(.17, .31)
    retain = rng.uniform(.964, .986)
    initial = np.array([[1.25, -.70, .97], [-.91, .94, -1.20]])

    def step(x, y, z, u, v, law):
        angle = tip * u
        phase = bias + sweep * v + .07 * z
        if law:
            phase += .48 + .23 * z - .34 * u * v
        ca, sa = np.cos(angle), np.sin(angle)
        cb, sb = np.cos(phase), np.sin(phase)
        q = ca * y - sa * z
        return (retain * (cb * x - sb * q),
                retain * (sb * x + cb * q),
                retain * (sa * y + ca * z) + (1 - retain) * .58)

    return initial, step


def _diode(rng):
    # Two Peltier plates exchange heat through an oriented thermal diode.
    # Temperatures are signed deviations from ambient.
    k = rng.uniform(.107, .151)
    leak = rng.uniform(.049, .081)
    power = rng.uniform(.46, .58)
    initial = np.array([[1.48, -.24], [-1.12, -.58]])

    def step(x, y, u, v, law):
        d = x - y
        direction = -1 if law else 1
        flux = k * d * (1 + .78 * direction * np.tanh(2 * d))
        left = (1 - leak) * x - flux + power * u
        right = (1 - 1.3 * leak) * y + flux + power * .91 * v
        if law:
            # Reconfigured thermoelectric bridge couples both currents.
            left -= power * .82 * v
            right += power * .70 * u
        return left - .018 * x**3, right - .018 * y**3

    return initial, step


def _shuttle(rng):
    # A spring-loaded slider with a variable brake and two hard stops.
    drag = rng.uniform(.86, .92)
    spring = rng.uniform(.17, .24)
    force = rng.uniform(.36, .47)
    restitution = rng.uniform(.47, .76)
    initial = np.array([[1.27, -.31], [-.86, .48]])

    def step(x, speed, u, v, law):
        stiffness = spring + (.34 if law else 0.)
        brake = drag - .12 * v**2
        kick = force * u - stiffness * x - .055 * x**3
        vel = brake * speed + kick
        pos = x + vel
        hit = np.abs(pos) > 1.86
        return np.clip(pos, -1.86, 1.86), np.where(hit, -restitution * vel, vel)

    return initial, step


def _surface(rng):
    # Two adsorbates share a fixed number of sites. Components are scaled
    # coverages centered on one third. Negative drive strips molecules.
    on = rng.uniform(.32, .42)
    off = rng.uniform(.22, .30)
    exchange = rng.uniform(.30, .44)
    initial = 4.5 * (np.array([[.76, .08], [.09, .79]]) - 1 / 3)

    def step(x, y, u, v, law):
        a, b = x / 4.5 + 1 / 3, y / 4.5 + 1 / 3
        free = 1 - a - b
        pu, pv = np.maximum(u, 0), np.maximum(v, 0)
        da = on * free * pu - off * a * (pu - u)
        db = on * free * pv - off * b * (pv - v)
        if law:
            # A catalytic treatment enables displacement on occupied sites.
            swap = exchange * (pu * b - pv * a)
            da += swap
            db -= swap
        return x + 4.5 * da, y + 4.5 * db

    return initial, step


def _readout(rng, initial):
    d = initial.shape[1]
    # Five evenly spaced lines (plane) or a five-ray cone (space), then
    # randomize orientation, polarity, channel order, gains and zero points.
    t = np.arange(5) * (np.pi if d == 2 else 2 * np.pi) / 5
    w = np.column_stack((np.cos(t), np.sin(t)))
    if d == 3:
        w = np.column_stack((w, np.full(5, 1 / np.sqrt(2)))) * np.sqrt(2 / 3)
    w = w[rng.permutation(5)] @ np.linalg.qr(rng.standard_normal((d, d)))[0]
    w *= rng.choice([-1., 1.], size=(5, 1))
    w *= rng.uniform(1.58, 1.93, size=(5, 1))
    zero = rng.uniform(-1., 1., size=5)
    b = np.sign(zero) * (.84 + .60 * np.abs(zero))
    j = rng.integers(5)
    alt, offset = w.copy(), b.copy()
    # Replace only one transducer, with a different direction and offset.
    unit = w[j] / np.linalg.norm(w[j])
    tangent = rng.standard_normal(d)
    tangent -= (unit @ tangent) * unit
    tangent *= 1.63 / np.linalg.norm(tangent)
    # Limit cancellation of the new zero point by either reset offset.
    choices = (.18 * w[j] + tangent, .18 * w[j] - tangent)
    alt[j] = min(choices, key=lambda p: np.max(np.abs(initial @ (p - w[j]))))
    offset[j] += rng.choice([-1., 1.]) * 2.80
    return (w, b), (alt, offset)


def _device(factory, rng):
    initial, step = factory(rng)
    initial *= rng.uniform(.94, 1.06, size=initial.shape)
    projections = _readout(rng, initial)

    def simulate(U, law=False, state=False, sensor=False):
        U = np.asarray(U, dtype=float)
        if U.ndim != 3 or U.shape[2] != 2:
            raise ValueError("U must have shape (N, T, 2)")
        x = tuple(np.full(len(U), a) for a in initial[int(state)])
        for u, v in U.transpose(1, 2, 0):
            x = step(*x, u, v, law)
        w, b = projections[int(sensor)]
        return np.column_stack(x) @ w.T + b

    return simulate


def make(g):
    """Return four (name, simulator) pairs for variant g in 0..15."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 16:
        raise ValueError("g must be an integer in 0..15")
    devices = (("Spin", _spin), ("ThermalDiode", _diode),
               ("Shuttle", _shuttle), ("Adsorption", _surface))
    return [(name, _device(factory, np.random.default_rng([23511, int(g), i])))
            for i, (name, factory) in enumerate(devices)]
