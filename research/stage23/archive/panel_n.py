"""Five resettable synthetic hydrology instruments. All readings are anomalies."""

import numpy as np


def _stilling(u, slope):
    n, t, _ = u.shape
    x, y = u[:, -1].T if t else np.zeros((2, n))
    return (1.7*x, 1.7*y, slope*(x+y), 1.2*(x-y), 1.5*x - 0.7*y)


def _catchment(u, capacity, seep, outlet, drain_gain, gate_gain):
    # Unit rain and a centered gate give a steady wet reference state.
    soil = np.full(len(u), capacity)
    channel = np.full(len(u), 1.0/outlet - 1.0)
    base = np.full(len(u), seep*capacity)
    spill = 1.0 - base
    flow = np.ones(len(u))
    for rain, gate in u.transpose(1, 2, 0):
        # Groundwater drains before the storm. Only the excess above field
        # capacity runs off, so a dry spell can absorb a subsequent pulse.
        base = (seep + drain_gain*gate)*soil
        wet = soil - base + (1.0 + rain)
        spill = np.maximum(wet - capacity, 0.0)
        soil = np.minimum(wet, capacity)
        # Conserve water through the reach, including retained upstream flow.
        available = channel + base + spill
        flow = (outlet + gate_gain*gate)*available
        channel = available - flow
    return (3.9*(soil - capacity), 2.1*(spill - (1.0 - seep*capacity)),
            1.8*(channel - (1.0/outlet - 1.0)), 6.4*(base - seep*capacity),
            2.65*(flow - 1.0))


def _bridge(soil, spill, channel, base, flow):
    # Differential sensor pairs with reversed polarities. The orthogonal
    # wiring preserves total signal energy at every path length.
    diff = 0.8*spill - 0.6*flow
    return (0.6*base - 0.8*channel, -0.8*flow - 0.6*spill,
            0.8*base + 0.6*channel, -0.8*soil - 0.6*diff,
            0.6*soil - 0.8*diff)


def _sluice(u, clearance):
    # Three mechanical linkages take up slack independently. The last two
    # transducers measure signed travel inside the clearances.
    x = y = left = right = cross = np.zeros(len(u))
    for x, y in u.transpose(1, 2, 0):
        center = 0.6*(x - y)
        left = np.clip(left, x - clearance, x + clearance)
        right = np.clip(right, y - 0.4, y + 0.4)
        cross = np.clip(cross, center - 0.31, center + 0.31)
    return (2.8*left, 3.0*right, 3.4*cross, 3.4*(x - left), 3.0*(y - right))


def _seiche(u, angle):
    # A damped transverse standing wave with a saturating response.
    a, b = 0.81*np.cos(angle), 0.81*np.sin(angle)
    x = y = dx = dy = np.zeros(len(u))
    for p, q in u.transpose(1, 2, 0):
        nx = np.tanh(a*x - b*y + p)
        ny = np.tanh(b*x + a*y + q)
        dx, dy = nx - x, ny - y
        x, y = nx, ny
    return (1.9*x, 1.9*y, 1.5*dx, 1.5*dy, 3.6*x*y)


def make(g):
    """Build the ordered panel for one of eight fixed site configurations."""
    if g not in range(8):
        raise ValueError("site index must be in 0..7")
    p, q, r = (((k*g) % 8 - 3.5)/3.5 for k in (3, 7, 5))
    basin = (2.35 + 0.12*p, 0.245 + 0.022*q, 0.36 + 0.035*r,
             0.105 + 0.012*r, 0.14 + 0.014*p)

    def instrument(model, *params):
        def measure(u):
            values = model(np.asarray(u, dtype=float), *params)
            return np.stack(values, axis=1)
        return measure

    def alternate(u, *params):
        return _bridge(*_catchment(u, *params))

    return [instrument(_stilling, 1.2 + 0.1*p),
            instrument(_catchment, *basin),
            instrument(_sluice, 0.34 + 0.05*q),
            instrument(alternate, *basin),
            instrument(_seiche, 1.1 + 0.26*r)]
