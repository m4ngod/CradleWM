"""Local contract checks, using only the simulator and fresh probe inputs."""

import numpy as np

if __package__:
    from . import make
else:
    from __init__ import make


def check():
    rng = np.random.default_rng(0x8B291A)
    x = rng.uniform(-1.0, 1.0, size=(20000, 8, 3))
    probes = np.concatenate((x[:11], np.ones_like(x[:1]),
                             -np.ones_like(x[:1]), np.zeros_like(x[:1])))
    probes.setflags(write=False)
    order = rng.permutation(len(probes))
    kinds = ["familiar"] * 2 + ["recombine"] * 2 + ["joint"] * 2 + ["null", "hidden"]
    names = [pair[0] for pair in make(0)]
    assert len(set(names)) == 8 and all(name and name.isascii() for name in names)
    for group in range(16):
        pairs = make(group)
        rebuilt = make(group)
        assert [p[0] for p in pairs] == names and [p[1] for p in pairs] == kinds
        for i, (_, kind, source, target) in enumerate(pairs):
            for readout, replica in zip((source, target), rebuilt[i][2:]):
                y = readout(probes)
                assert y.shape == (len(probes),) and y.dtype == np.float64
                assert np.isfinite(y).all()
                assert readout(probes[:0]).shape == (0,)
                np.testing.assert_array_equal(y, replica(probes))
                np.testing.assert_array_equal(y[order], readout(probes[order]))
                singles = np.concatenate([readout(row[None]) for row in probes])
                np.testing.assert_allclose(singles, y, atol=1e-13, rtol=1e-13)
                out = readout(x)
                if kind == "null":
                    assert not np.any(out)
                    continue
                assert 1.5 <= np.sqrt(np.mean(out**2)) <= 4
                assert abs(out.mean()) < 0.12
            if kind != "null":
                assert abs(np.corrcoef(source(x), target(x))[0, 1]) < 0.999
    print("OK")


if __name__ == "__main__":
    check()
