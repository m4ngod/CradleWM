"""Archived simulated instruments, re-exposed with Stage 19 controls.
The labels and rare-case pairs are for evaluation, never input to the learner.
See ARCH.md for original equation sources and protocol differences.
"""
import operator
import numpy as np

# Stage 12 exam, held-out instrument shapes 8 through 11.
_BASE = 0x12C4A761


def _rng(g, kind, item=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([_BASE, g, kind, item])))


def _shape(j, rng):
    """Return an untared response in local dial coordinates."""
    draw = rng.uniform
    if j == 8:
        p, q, h = draw(1.16, 1.59), draw(.78, 1.24), draw(.33, .64)
        return lambda x, y: (p+y)*np.sin(h+q*x)
    if j == 9:
        p, q, h = draw(1.42, 1.83), draw(.12, .39), draw(.05, .33)
        return lambda x, y: (x+q)*(y+h)/(p**2+(x+q)**2+(y+h)**2)**2.5
    if j == 10:
        p, q, h = draw(.65, 1.13), draw(-.16, .22), draw(.13, .32)
        def contact(x, y):
            d = x+p*y-q
            return .5*(d+np.sqrt(d*d+h*h))
        return contact
    if j == 11:
        p, q, h = draw(.29, .86), draw(.09, .28), draw(.04, .19)
        c, s = np.cos(p), np.sin(p)
        return lambda x, y: c*((x+q)**2-(y+h)**2)+2*s*(x+q)*(y+h)
    raise ValueError("expected shape number 8 to 11")


def _calibrate(j, rng, grid):
    raw = _shape(j, rng)
    sx, sy, polarity = rng.choice([-1., 1.], size=3)
    swap = rng.integers(2)
    u, v, w = grid
    r = raw(u, v)
    zero = float(np.sum(w*r))
    scale = polarity*rng.uniform(2.65, 3.42)/float(np.sqrt(np.sum(w*(r-zero)**2)))
    def response(a, b):
        x, y = (b, a) if swap else (a, b)
        return scale*(raw(sx*x, sy*y)-zero)
    return response


def _source(f):
    def read(X):
        x = np.asarray(X, dtype=np.float64)
        return f(x[:, -1, 0], x[:, -1, 1])
    return read


def _servo(rng):
    r0, r1, limit = rng.uniform(.38, .52), rng.uniform(.12, .22), rng.uniform(7., 11.)
    lever = rng.uniform(1.72, 1.90)
    def fit(f):
        def read(X):
            x = np.asarray(X, dtype=np.float64)
            target = f(x[:, :, 0], x[:, :, 1])
            y = np.zeros(len(x))
            for t in range(x.shape[1]):
                d = target[:, t] - y
                y += (r0+r1*x[:, t, 2])*d/np.sqrt(1+(d/limit)**2)
            return lever*y
        return read
    return fit


def _resonator(rng):
    omega, zeta = rng.uniform(.98, 1.30), rng.uniform(.21, .36)
    depth, stop = rng.uniform(.20, .46), rng.uniform(5.8, 9.2)
    damp = omega*zeta
    freq = np.sqrt(omega**2-damp**2)
    ec = np.exp(-damp)*np.cos(freq)
    es = np.exp(-damp)*np.sin(freq)/freq
    m00, m01, m10, m11 = ec+damp*es, es, -omega**2*es, ec-damp*es
    def fit(f):
        def read(X):
            x = np.asarray(X, dtype=np.float64)
            demand = f(x[:, :, 1], -x[:, :, 0])
            drive = (1 + depth*x[:, :, 2])*stop*np.tanh(demand/stop)
            pos = np.zeros(len(x))
            vel = np.zeros(len(x))
            for t in range(x.shape[1]):
                q = drive[:, t]
                d = pos-q
                pos, vel = q + m00*d + m01*vel, m10*d + m11*vel
            return pos
        return read
    return fit



def _dial_and_mounts(g):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    grid = (nodes[:, None], nodes[None, :], np.outer(weights, weights)/4)
    j = 8+g
    f = _calibrate(j, _rng(g, 3, j), grid)
    return _source(f), _servo(_rng(g, 1))(f), _resonator(_rng(g, 2))(f)


# Stage 13 physical.study.plant("fresh", g), terminal output only.
def _slot(g):
    rng = np.random.default_rng(80+g)
    width = rng.uniform(.7, 1.4)
    lever = rng.uniform(1.17, 1.32)
    def output(u):
        h = np.zeros(len(u))
        for x in (4*u[:, :, 0]).T:
            h = np.clip(h, x-width, x+width)
        return lever*h
    return output


# Stage 13 stress.extra, group g and instrument index 1.
def _pottery(g):
    # 0 = clay. Each later phase has a plain and a painted version.
    def step(s, a):
        if not s:
            return (1, 1) if a == 0 else (0, 0)
        phase, painted = divmod(s - 1, 2)
        if a == 1 and phase == (g & 1):
            return s + 1 - painted, 0
        if a == 2 and phase == 0:
            return s + 2, 1
        if a == 3 and phase in (1, 2):
            return s + 2, 1
        if a == 4 and phase >= 2:
            pattern = painted == ((g >> 1) & 1)
            thickness = phase == 2 + ((g >> 2) & 1)
            if pattern and thickness:
                return 0, 2
            if not (pattern or thickness):
                return 0, -2
            return 0, -1 if g & 8 else 1
        return s, 0

    return 9, step


def _order(g, k):
    if g not in range(16) or k not in (0, 1):
        raise ValueError("expected group 0..15 and instrument 0 or 1")
    index = (37 * g + 53 * k + 17) % 120
    pool = list(range(5))
    order = []
    while pool:
        index, pos = divmod(index, len(pool))
        order.append(pool.pop(pos))
    return order



def _buttons(g):
    size, step = _pottery(g)
    order = _order(g, 1)
    pairs = np.asarray([[step(s, a) for a in order] for s in range(size)])
    def final(u):
        s = np.zeros(len(u), dtype=int)
        y = np.zeros(len(u), dtype=int)
        button = np.minimum(4, np.floor(2.5*(u[:, :, 0]+1)).astype(int))
        for b in button.T:
            s, y = pairs[s, b].T
        return y
    return final


def pottery_pairs(g, t=8):
    """Evaluation only. Rows are painted, plain. All preterminal readings agree."""
    if not 0 <= g < 4 or t < 5:
        raise ValueError("require groups 0..3, horizon >=5")
    order = _order(g, 1)
    u = np.zeros((2, t, 2))
    for i, paint in enumerate((1, 0)):
        recipe = [0, 2, paint] if g & 1 else [0, paint, 2]
        recipe += [0]*(t-5) + [3, 4]
        u[i, :, 0] = [(order.index(a)-2)*.4 for a in recipe]
    return u


# Stage 14 exam14.make(g), tool 1.
def _thermal(g):
    # Permute 16 equally spaced settings differently for each dimension.
    def setting(low, high, stride, offset):
        return low + (high - low) * ((stride * g + offset) % 16) / 15.0

    # Two thermally expanding columns carry a bar. Each has a local
    # resistive heater plus one shared heater. Displacements are relative
    # to equilibrium at one third of rated power on all three heaters.
    retention = setting(0.53, 0.76, 9, 5)
    exchange = setting(0.04, 0.18, 5, 0)
    common_power = setting(0.18, 0.42, 3, 8)
    expansion = setting(21.5, 23.5, 13, 2)

    def thermal(u, fraction):
        # Integrate the half-sum and half-difference of column temperatures.
        mean = np.zeros(len(u))
        diff = np.zeros(len(u))
        for voltages in u.transpose(1, 0, 2):
            left, right, shared = (voltages ** 2 - 1 / 3).T
            heat = (left + right) / 2 + common_power * shared
            mean = retention * mean + (1 - retention) * heat
            diff = retention * (1 - 2 * exchange) * diff + (1 - retention) * (left - right) / 2
        return expansion * (mean + (1 - 2 * fraction) * diff)


    return (lambda x: thermal(x, .12)), (lambda x: thermal(x, .82))


def _adapter(fn):
    def world(commands):
        u = np.asarray(commands, dtype=float)
        if u.ndim != 3 or u.shape[2] != 2:
            raise ValueError("expected N by T by 2 controls")
        if u.shape[1] == 0:
            return np.zeros((len(u), 5))
        # The third actuator, where present, receives the delayed first control.
        z = np.zeros(u.shape[:2])
        z[:, 1:] = u[:, :-1, 0]
        y = fn(np.concatenate((u, z[:, :, None]), axis=2))
        return np.repeat(np.asarray(y, float)[:, None], 5, axis=1)
    return world


def make(g):
    g = operator.index(g)
    if g not in range(4):
        raise ValueError("expected group 0..3")
    names = ('dial12', 'servo12', 'beam12', 'slot13', 'pottery13', 'thermal14', 'thermal14b')
    devices = (*_dial_and_mounts(g), _slot(g), _buttons(g), *_thermal(g))
    return [(name, _adapter(device)) for name, device in zip(names, devices)]
