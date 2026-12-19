"""Sealed CWM12-A exam. NumPy only. The public entry point is make(g)."""
import operator
import numpy as np

__all__ = ["make"]
_BASE = 0x12C4A761


def _rng(g, kind, item=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([_BASE, g, kind, item])))


def _shape(j, rng):
    """Return an untared response in local dial coordinates."""
    draw = rng.uniform
    if j == 0:
        p, q = draw(.27, .64), draw(.72, 1.24)
        return lambda x, y: x + p*y + q*x*y
    if j == 1:
        p, q = draw(1.25, 1.65), draw(.42, .85)
        return lambda x, y: np.sqrt((p+x)**2 + (q+y)**2)
    if j == 2:
        p, q = draw(1.06, 1.30), draw(.69, .91)
        return lambda x, y: (p+x)*np.sqrt(1 + q*y)
    if j == 3:
        p, q = draw(.50, .69), draw(-.4, .4)
        return lambda x, y: (x+q)/(1-p*y)
    if j == 4:
        p, q = draw(1.23, 1.85), draw(.6, 1.05)
        return lambda x, y: np.tanh(p*(x-q*y))
    if j == 5:
        p, q = draw(.63, .92), draw(.55, .85)
        return lambda x, y: np.expm1(p*x + q*y)
    if j == 6:
        p, q = draw(.7, 1.1), draw(.92, 1.65)
        # Positive-stiffness cubic spring. Solve s + q*s**3 = x + p*y.
        k = np.sqrt(3*q)
        return lambda x, y: (2/k)*np.sinh(np.arcsinh(1.5*k*(x+p*y))/3)
    if j == 7:
        p, q, h = draw(.85, 1.6), draw(.21, .49), draw(.19, .47)
        return lambda x, y: np.exp(-p*((x-q)**2 + (y-h)**2))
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
    if j == 12:
        p = draw(.46, 1.18)
        return lambda x, y: x+p*y
    raise ValueError("unknown active device")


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
            for t in range(8):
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
            for t in range(8):
                q = drive[:, t]
                d = pos-q
                pos, vel = q + m00*d + m01*vel, m10*d + m11*vel
            return pos
        return read
    return fit


def _unrelated(rng):
    # Random finite-memory Volterra response with two independent quadratic modes.
    w = rng.normal(size=(5, 24))
    w = w*np.sqrt(3/np.sum(w*w, axis=1, keepdims=True))
    kl0, mn0 = np.dot(w[1], w[2])/3, np.dot(w[3], w[4])/3
    a, b, c = rng.uniform(.7, .96), rng.uniform(.33, .56), rng.uniform(.18, .42)
    scale = rng.uniform(2.25, 3.15)/np.sqrt(a*a+b*b+c*c)
    def read(X):
        x = np.asarray(X, dtype=np.float64).reshape(len(X), 24)
        y, k, l, m, n = (np.sum(x*row, axis=1) for row in w)
        return scale*(a*y+b*(k*l-kl0)+c*(m*n-mn0))
    return read


def _zero(X):
    return np.zeros(len(X))


def make(g):
    """Create 8 teaching, 4 held-out, 1 linear and 1 null (source,A,B,C) tuple."""
    g = operator.index(g)
    if not 48 <= g < 64:
        raise ValueError("g must be in 48..63")
    motor = _servo(_rng(g, 1))
    beam = _resonator(_rng(g, 2))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    grid = (nodes[:, None], nodes[None, :], np.outer(weights, weights)/4)
    result = []
    for j in range(13):
        f = _calibrate(j, _rng(g, 3, j), grid)
        result.append((_source(f), motor(f), beam(f), _unrelated(_rng(g, 4, j))))
    result.append((_zero,)*4)
    return result

