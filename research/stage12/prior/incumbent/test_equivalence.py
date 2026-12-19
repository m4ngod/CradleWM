"""From stage11/ run python -B -m incumbent.test_equivalence.

Synthetic smoke examples, independent of all evaluation mechanisms and seeds.
"""
import json
import time
import numpy as np
import incumbent as old


def run():
    paths = set()
    trials = []
    for i in range(5):
        g = np.random.default_rng(49125 + i)
        A = g.uniform(-1., 1., (464, 8, 3))
        pool, rx, tx = A[:192], A[192:208], A[208:]
        signal = [np.zeros(len(A)), 7 * A[:, 1, 1], 5 * np.sin(4 * A[:, 3, 0]),
                  18 * np.sin(4 * A[:, :, 2]).mean(1),
                  20 * np.tanh(2 * (A[:, :, 0] + .4*A[:, :, 1])).mean(1)][i]
        noisy = signal + g.normal(0, .35*np.sqrt(2), len(A))
        ry = noisy[192:208].copy()
        seen = []

        def measure(j):
            assert 0 <= j < 192 and j not in seen
            seen.append(j)
            return noisy[j]

        t = time.perf_counter()
        ids, y = old.acquire(pool, measure)
        assert ids == seen and len(seen) == 48 and ids[:8] == list(range(8))
        m = old.fit(pool[ids], y, pool=pool, ids=ids)
        elapsed = time.perf_counter() - t
        json.dumps(m.info, allow_nan=False)
        assert (m.alarm, m.info["diagnostic"], m.info["rmse"]) == old._rt.check_prefix(pool, ids, y)
        assert m.alarm == (m.info["rmse"] > m.info["threshold"])
        assert not set(m.info["prefix_rmse"]) & {"curve", "projection"} or m.alarm
        scores = m.info["prefix_rmse"]
        assert scores[m.info["full"]] <= scores[m.info["program"]]
        snapshots = [f(tx) for f in (m.program, m.full, m.kernel)]
        submit = m.stage(rx)
        out = submit(ry)
        for p, f in zip(snapshots, (m.program, m.full, m.kernel)):
            assert p.shape == (256,) and np.isfinite(p).all()
            np.testing.assert_array_equal(p, f(tx))
        paths.add(m.alarm)
        seen.clear()
        held = []

        def read():
            assert ids == seen and not held
            held.append(True)
            return ry.copy()

        ref, state = old._combined.learn(pool, measure, rx, read, audit=True)
        assert held == [True] and state["ids"] == ids and state["trigger"] == m.alarm
        for ours, orig in [("program", "v9"), ("curve", "grow"),
                           ("full", "full"), ("kernel", "gp")]:
            np.testing.assert_allclose(out[ours](tx), ref[orig](tx), rtol=0., atol=1.e-11)
        np.testing.assert_allclose(m.kernel(tx), ref["gp_raw"](tx), rtol=0., atol=1.e-11)
        np.testing.assert_array_equal(m.full(tx), m.predict(tx))
        trials.append(dict(case=i, seconds=round(elapsed, 4), alarm=m.alarm,
                           single=m.info["full"], native=out["keys"]))
        print(trials[-1], flush=True)
    assert paths == {False, True}
    assert any(t["native"]["full"] in ("projection", "curve") for t in trials)
    assert any(t["native"]["full"] == "keep" for t in trials)
    bare = old.fit(pool[ids], y)
    assert bare.info["pool_size"] == 48 and np.isfinite(bare.predict(tx)).all()
    for bad in (dict(ids=ids), dict(pool=pool), dict(pool=pool, ids=ids[::-1])):
        try:
            old.fit(pool[ids], y, **bad)
        except ValueError:
            continue
        raise AssertionError("Malformed pool / ids accepted")
    print("Acquisition, alarm, frozen proposals and 25 predictor comparisons verified.")


if __name__ == "__main__":
    run()
