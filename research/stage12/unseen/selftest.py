"""Run from this directory with python -B selftest.py. Only synthetic data."""

import numpy as np

if __package__:
    from . import make
else:
    from __init__ import make


def calibration(j):
    def evaluate(x):
        a, b = x[:, -1, 0], x[:, -1, 1]
        if j == 0:
            return np.zeros(len(x))
        if j == 1:
            return 3 * np.sqrt(3) * a
        if j == 2:
            return 9 * a * b
        if j == 3:
            return 3 * np.sqrt(45 / 4) * (b**2 - 1 / 3)
        t = j * np.pi / 20
        return 3 * (np.sqrt(2) * np.sin(np.pi * (a + b)) * np.cos(t)
                    + np.sqrt(1.5) * (a - b) * np.sin(t))
    return evaluate


def unused(_):
    raise AssertionError("An unrelated function was called")


def run():
    x = np.random.default_rng(91).uniform(-1, 1, (4096, 8, 3))
    x.setflags(write=False)
    devices = [(calibration(j), unused, unused, unused) for j in range(14)]
    rms = []
    for g in range(16):
        out = make(g, devices)
        repeated = make(g, devices)
        assert len(out) == 14
        for j, (source, a, b, independent) in enumerate(out):
            assert source is devices[j][0] and independent is devices[j][3]
            for k, readout in enumerate((a, b), 1):
                y = readout(x)
                assert y.shape == (len(x),) and np.isfinite(y).all()
                np.testing.assert_array_equal(y[::257], repeated[j][k](x[::257]))
                assert readout(x[:0]).shape == (0,)
                if j == 0:
                    assert np.all(y == 0)
            if j:
                rms.append([np.sqrt(np.mean(f(x)**2)) for f in (a, b)])
        _, a, b, _ = out[1]
        np.testing.assert_array_equal(b(x), b(x[:, ::-1]))
        assert not np.allclose(a(x), a(x[:, ::-1]))
        probe = np.zeros((8, 8, 3))
        probe[np.arange(8), np.arange(8), :2] = 0.6
        assert np.all(np.diff(a(probe)) > 0)
        assert np.all(b(probe) > 0)
        probe[:, :, 0] = 0.0
        np.testing.assert_allclose(b(-probe), -b(probe))
    print("RMS in mm (A and B columns), min / median / max")
    print(np.quantile(rms, [0., .5, 1.], axis=0))


if __name__ == "__main__":
    run()
