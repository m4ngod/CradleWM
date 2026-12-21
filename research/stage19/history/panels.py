"""Historical worlds only. Names are evaluation metadata, never model inputs."""
from functools import partial
import numpy as np

if __package__:
    from . import z15a, z16b, z17c, z18a
else:
    import z15a, z16b, z17c, z18a


def _resonance(g):
    # stage9/active/trials.py, sample(g,n=6,split=0), single, object zero.
    # Draw all six objects in the original order before indexing the first.
    rng = np.random.default_rng([781523, 0, g])
    f0 = np.exp(rng.uniform(0., np.log(3.), (6, 1)))[0, 0]
    z = rng.uniform(.018, .058, (6, 1))[0, 0]
    amplitude = rng.uniform(.42, .73, (6, 1))[0, 0]

    def simulate(u):
        if u.shape[1] == 0:
            return np.zeros((len(u), 5))
        f = 3. ** ((u[:, -1, 0] + 1.) * .5)
        y = amplitude * f0**2 / np.hypot(f0**2 - f**2, 2*z*f*f0)
        return np.repeat(y[:, None], 5, axis=1)

    return simulate


def make(g):
    """Return 34 named callables for historical stream g, preserving visit order."""
    if not isinstance(g, (int, np.integer)) or not 0 <= g < 4:
        raise ValueError("Expected an integer in 0..3")
    g = int(g)
    samples = [("s9_resonance", _resonance(g))]
    name, diode = z15a.make(g)[1]
    assert name == "ThermalDiode"
    samples.append(("s15_A", diode))
    for change in ("law", "state", "sensor"):
        samples.append(("s15_" + change, partial(diode, **{change: True})))
    roles = ("A", "B", "state", "sensor", "law", "joint", "hard", "return", "cross")
    for prefix, factory in (("s16_", z16b.make), ("s17_", z17c.make)):
        samples.extend((prefix + k, f) for k, f in zip(roles, factory(g), strict=True))
    rng = np.random.default_rng([183734, ord("a"), g])
    order = [0, 1, *rng.permutation([2, 3, 4]), 5, 6, 7, *rng.permutation([8, 9, 10])]
    roles = (*roles[:7], "decoy", "return", "cross", "related")
    crane = z18a.make(g)
    samples.extend(("s18_" + roles[i], crane[i]) for i in order)
    return samples
