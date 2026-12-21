"""Read-only spot check of Stage 25. Use --smoke without any private files."""
import argparse
from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
FAMILIES = "abcdef"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"hash mismatch {path}")


def panel(c, j):
    def make(name):
        return importlib.import_module("worlds." + name).make(j)
    if c in "abc":
        s, r, d = make(c)
        return dict(S=s, R=r, D=d, X=make(chr(ord(c) + 3)))
    s = make(c)
    rot = np.linalg.qr(np.random.default_rng([250000, ord(c)]).normal(size=(5, 5)))[0]
    return dict(S=s, R=lambda x: (s(x)[0] @ rot, None))


def replay(c, j, k):
    import learner as m
    import probe
    from frozen import grow24 as g
    out = {}
    for role, world in panel(c, j).items():
        def rng(tag):
            return np.random.default_rng([250321, ord(c), j, k, ord(role), tag])

        def paths(h):
            return rng(100+h).uniform(-1, 1, (512, h, 2))

        src = role == "S"
        gen = rng(0)
        u = gen.uniform(-1, 1, (12 if src else 3, 8, 2))
        y = world(u)[0] + gen.normal(0, .06, (len(u), 8, 5))
        seed = int(rng(1).integers(2**31))
        if src:
            p, old, q, menu = m.compete(u, y, seed)
            require(len(menu) == 6, "initial menu")
        else:
            local, expanded, graph, op = m.scratch(u, y, seed)
            models = {name: m.fit(rule, u, y) for name, rule in
                      dict(cold=local[1], scratch=expanded[1], graph=graph, resource=op).items()}
            for name, rule in specs.items():
                models[name] = m.fit(rule, u, y)
                cost = m.cv(rule, u, y) + .004
                for prefix, flag, fallback, threshold in (
                        ("std", "take", "cold", local[0]),
                        ("adv", "newtake", "scratch", expanded[0])):
                    out[f"{role}_{name}_{flag}"] = cost < threshold
                    models[prefix + name] = models[name if cost < threshold else fallback]
            p, q = models["stdprior"], models["proposal"]

        if role in "SRX":
            pool = rng(2).uniform(-1, 1, (16, 64, 2, 8, 2))
            pool[:, :, 1, -3:] = pool[:, :, 0, -3:]
            noise = rng(3).normal(0, .06, (16, 2, 8, 5))
            choices, context = probe.choose(p, q, u, y, pool, src)
            require(set(choices) == {"legacy", "random", "active", "cover"}, "policies")
            for name, ix in g.select(p, q, pool[0], u).items():
                policy = "legacy" if name == "active" else name
                require(choices[policy][0] == ix, f"draw 0 {policy}")
            for name, ix in choices.items():
                require(ix.shape == (16,) and ((ix >= 0) & (ix < 64)).all(), "pair indices")
                x = pool[np.arange(16), ix]
                obs = world(x.reshape(32, 8, 2))[0].reshape(noise.shape) + noise
                data = probe.grade(context, ix, obs)
                verdict = g.validate(p, q, x[0], obs[0])
                for key in ("z", "gain", "gate"):
                    np.testing.assert_allclose(data[key][0], verdict["write" if key == "gate" else key],
                                               rtol=1e-9, atol=1e-9)
                for key, val in dict(data, id=ix).items():
                    out[f"{role}_{name}_{key}"] = val
                if name == "active":
                    query, response = x[0], obs[0]

        if src:
            old_x = pool[0, g.select(p, old, pool[0], u)["active"]]
            old_y = world(old_x)[0] + noise[0]
            write = g.validate(p, old, old_x, old_y)["write"]
            specs = dict(prior=p.spec, s24=old.spec if write else p.spec,
                         s24raw=old.spec, proposal=q.spec)
            out.update(rules=json.dumps(specs, sort_keys=True, separators=(",", ":"), allow_nan=False),
                       oldwrite=write, grew24=p.spec != old.spec, grew25=p.spec != q.spec,
                       bounded="ops" in q.spec)
            models = dict(s24=m.fit(specs["s24"], np.vstack((u, old_x)), np.vstack((y, old_y))))
            u, y = np.vstack((u, query)), np.vstack((y, response))
            for name, rule in specs.items():
                if name != "s24":
                    models[name] = m.fit(rule, u, y)
            models.update({f"opt{i}": m.fit(rule, u, y) for i, rule in enumerate(menu)})
            if "lags" not in q.spec:
                for key, x in (("cal", rng(400).uniform(-1, 1, (128, 8, 2))), ("hold", paths(8))):
                    states = q.states(x)[0]
                    out["state_" + key] = states[..., -1]
                    out["peak_" + key] = abs(states).max()

        q = models["proposal"]
        models["dense"] = m.fit(dict(q.spec, features=list(range(23))), u, y) if "ops" in q.spec else q
        if "lags" in q.spec:
            models.update(clear=q, refit=q)
        else:
            models.update(clear=replace(q, clear=True), refit=m.fit(q.spec, u, y, True))
            one_step = q.rollout(u.reshape(-1, 1, 2)).reshape(y.shape)
            np.testing.assert_allclose(models["clear"].rollout(u), one_step, atol=1e-9, rtol=1e-9)
        for h in (8, 32):
            x = paths(h)
            for name, model in models.items():
                if h == 32 and name not in ("prior", "proposal", "s24", "stdprior", "stdproposal", "stds24"):
                    continue
                terminal = model.rollout(x)[:, -1]
                require(terminal.shape == (512, 5), "terminal shape")
                out[f"{role}_err_{name}{h}"] = terminal
    for key, value in out.items():
        if key != "rules":
            require(np.isfinite(value).all(), key)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="rebuild a0_00 in memory, no archive comparison")
    smoke = parser.parse_args().smoke
    protocol = json.loads((ROOT / "protocol.lock").read_text("utf8"))
    required = {"PLAN.md", "learner.py", "probe.py", "run.py", "contrasts.py", "frozen/grow24.py"}
    required.update(f"worlds/{c}.py" for c in FAMILIES)
    require(required <= protocol.keys(), "incomplete protocol lock")
    for name, digest in protocol.items():
        verify(ROOT / name, digest)
    if not smoke:
        archive = ROOT / "private"
        manifest = json.loads((archive / "forecast.lock").read_text("utf8"))
        expected = {f"{c}{j}_{k:02d}.npz" for c in FAMILIES for j in range(8) for k in range(12)}
        require(set(manifest) == expected, "expected 576 distinct forecast archives")
    for i, c in enumerate("a" if smoke else FAMILIES):
        name = f"{c}{i}_{i:02d}.npz"
        if not smoke:
            verify(archive / name, manifest[name])
        rebuilt = replay(c, i, i)
        if smoke:
            print(f"Smoke passed: {len(rebuilt)} fields regenerated without private files.")
            return
        with np.load(archive / name, allow_pickle=False) as saved:
            require(set(saved.files) == set(rebuilt) | {"external", "flow23"}, f"{name} field set")
            for key, value in rebuilt.items():
                a, b = saved[key], np.asarray(value)
                msg = f"{name} {key}"
                require(a.shape == b.shape and a.dtype.kind == b.dtype.kind, msg)
                if b.dtype.kind == "f":
                    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=False, err_msg=msg)
                else:
                    np.testing.assert_array_equal(a, b, err_msg=msg)
        print(f"{name}: hash and {len(rebuilt)} reconstructed fields passed", flush=True)
    print("Six fits verified. Stage 23 external and flow23 arrays covered by file hashes only.")


if __name__ == "__main__":
    main()
