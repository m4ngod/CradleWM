"""Read-only audit of one stage 30 run. Usage: python -B audit30.py RUN_DIR"""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


KEY = ("f", "j", "r", "mode")
SHAPE = (128, 5)
BATCHES = {(6, 12, 6, 3): "main", (3, 8, 4, 3): "development"}
MODES = ("affine", "dynamic", "instant", "overall")
REQUIRED = set("""
    active_edit random_edit full_edit active_freeze random_freeze full_freeze
    old4 active_refit active_instant active_reset active_prior local local_rebuild
    random_refit full_refit active_reselect active_create active_before
""".split())
FIXED = dict(active_create="edit_h", active_before="initial_h", active_instant="instant12",
             active_reset="reset", local="affine", local_rebuild="local_rebuild")
PARENTS = ("affine", "initial_i", "initial_h")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, label):
    require(math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{label}: {actual} vs expected {expected}")


def flag(value):
    if str(value).lower() in ("true", "false"):
        return int(str(value).lower() == "true")
    number = float(value)
    require(number in (0, 1), f"not binary: {value}")
    return int(number)


def rows_by_key(folder):
    groups = defaultdict(dict)
    with (folder / "results.csv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        names = reader.fieldnames or []
        needed = set(KEY) | set("arm R forced S R0 S0 reuse loop harm selected diagnosis write".split())
        require(len(names) == len(set(names)) and needed <= set(names),
                f"duplicate headers or missing fields: {sorted(needed - set(names))}")
        for row in reader:
            require(None not in row and None not in row.values(), f"ragged line {reader.line_num}")
            key = tuple(int(row[name]) for name in KEY)
            arm = row["arm"]
            require(min(key) >= 0 and arm.strip() == arm and arm and arm not in groups[key],
                    f"invalid or duplicate key: {key} {arm}")
            groups[key][arm] = row
    require(groups, "empty results")
    sizes = tuple(max(values) + 1 for values in zip(*groups))
    require(sizes in BATCHES and len(groups) == math.prod(sizes), f"invalid batch: {sizes}")
    files = {"%d_%d_%d_%d.npz" % key for key in groups}
    for kind in ("pred", "raw"):
        actual = {p.name for p in (folder / kind).glob("*.npz")}
        require(actual == files,
                f"{kind} mismatch: missing {sorted(files - actual)[:3]}, extra {sorted(actual - files)[:3]}")
    lock = json.loads((folder / "predictions.lock").read_text(encoding="utf-8"))
    require(set(lock) == {"pred/" + name for name in files}, "prediction lock coverage")
    for name in files:
        path = folder / "pred" / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == lock["pred/" + name],
                f"prediction lock mismatch for {name}")
    return groups, sizes


def numeric(data, name, shape):
    array = data[name]
    require(array.shape == shape and array.dtype.kind in "fiub" and np.isfinite(array).all(),
            f"invalid {name} shape, type or values")
    return array


def mae(pred, truth):
    return float(np.abs(pred.astype(float) - truth.astype(float)).mean())


def improves(score, baseline):
    return baseline - score >= 0.02 and score <= 0.9 * baseline


def fingerprint(record):
    s = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


def features(x, rec):
    """Interpret the saved feature description directly, without the learner."""
    cols = []
    for k, (u, v, cut, *_) in zip(rec["ids"], rec["knots"]):
        drive = np.maximum(x[..., 0]*u + x[..., 1]*v - cut, 0)
        j = k % 16
        if j < 4:
            col = drive ** (1., 2., 3., .5)[j]
        elif j < 10:
            col = np.tanh(drive*(.5, 1., 1.7, 2.5, 4., 8.)[j-4])
        else:
            col = drive / (1 + drive*(.25, .5, 1., 2., 4., 8.)[j-10])
        cols.append(col)
    if rec["H"]:
        h = np.array(rec["H"])
        theta = np.array(rec["theta"]) if rec["theta"] is not None else np.zeros((len(h), 2))
        d = np.maximum(x @ h[:, :2].T - h[:, 2], 0)
        state = np.zeros_like(d[..., 0, :])
        for t in range(x.shape[-2]):
            drive = d[..., t, :] ** h[:, 4]
            rate = np.clip(h[:, 3] + theta[:, 0] + theta[:, 1]*np.tanh(d[..., t, :]), -.98, .98)
            value = rate*state + drive
            update = np.where(h[:, 5] == 1, np.tanh(1.7*value), value)
            reset = np.where(h[:, 5] == 1, np.tanh(1.7*drive), drive)
            if rec["kind"] == "prior":
                reset = 0.
            d[..., t, :] = np.where(h[:, 5] == 2, state, update - reset)
            state = update
        cols.extend(np.moveaxis(d if rec["kind"] != "reset" else d*0., -1, 0))
    return np.stack(cols, -1) if cols else x[..., :0]


def diagnose(q, y):
    require(np.array_equal(q[:, 0], np.roll(q[:, 1], 4, axis=1)), "not crossed")
    first, second = y[:, 0], np.roll(y[:, 1], 4, axis=1)
    avg = ((first + second)/2).reshape(32, 5)
    design = np.column_stack((np.ones(32), q[:, 0].reshape(32, 2)))
    residual = avg - design @ np.linalg.pinv(design) @ avg
    g = 2*np.sum(residual**2)/.035**2
    h = np.sum((first-second)**2)/(2*.035**2)
    # 97.5th percentiles for chi-squared laws with 145 and 160 degrees of freedom.
    return (2 if h > 196.91514232936137 else int(g > 180.22912239203495)), g, h


def check_paths(data, seed, predict):
    """Reconstruct command slots with the prescribed mode-independent seeds."""
    f, j, rep = seed
    rnd = np.random.default_rng([270410, f, j, rep])
    u = rnd.uniform(-.23, .23, (12, 8, 2))
    rnd.normal(size=(12, 8, 5))
    pool = rnd.uniform(-1, 1, (6, 32, 2, 8, 2))
    pool[:, :, 1, 5:] = pool[:, :, 0, 5:]
    indices = numeric(data, "formation", (5,))
    require(indices.dtype.kind in "iu" and (indices >= 0).all() and (indices < 32).all(),
            "invalid formation indices")
    formed = pool[np.arange(5), indices].reshape(10, 8, 2)
    require(np.array_equal(u, data["u"]) and np.array_equal(formed, data["x"]), "source paths")
    rnd.normal(size=(18, 8, 5))
    rnd.random((5, 32, 2, 8, 2))
    rnd.normal(size=(5, 5))
    require(np.array_equal(rnd.uniform(-1, 1, (3, 8, 2)), data["t"]), "local paths")
    rnd.normal(size=(3, 8, 5))
    rnd.random((128, 8, 1))
    rnd.integers(0, 96, size=(2, 128, 8))
    _, source, receiver = rnd.uniform(-1, 1, (3, 128, 8, 2))

    rnd = np.random.default_rng([270611, f, j, rep])
    x = rnd.uniform(-1, 1, (4, 32, 2, 8, 2))[:, :, 0]
    menu = np.stack((x, np.roll(x, 4, axis=2)), axis=2)
    require(np.array_equal(menu[2:, 0], data["valid"]), "validation slots")
    a, b, c = (predict(menu, name) for name in PARENTS)
    disagreement = ((a-b)**2 + (b-c)**2 + (a-c)**2).sum(axis=(2, 3, 4))
    design = np.concatenate((np.ones_like(x[..., :1]), x), -1)
    y = (b[:, :, 0] + np.roll(b[:, :, 1], 4, axis=2))/2
    err = y - design @ np.linalg.pinv(design) @ y
    history = c[:, :, 0] - np.roll(c[:, :, 1], 4, axis=2)
    level = np.sum(err**2, axis=(-1, -2))*2/.035**2
    delayed = np.sum(history**2, axis=(-1, -2))/(2*.035**2)
    active, g, h = [], 0., 0.
    for p, q in zip(level, delayed):
        index = np.argmax((1 + g + p)*(1 + h + q))
        active.append(index)
        g += p[index]
        h += q[index]
    for policy, wanted in dict(old=active, active=active[:2], random=[0, 0],
                               full=disagreement[:2].argmax(axis=1)).items():
        require(np.array_equal(data[policy + "_id"], wanted), f"{policy} action selection")
        require(np.array_equal(data[policy + "_q"], menu[np.arange(len(wanted)), wanted]),
                f"{policy} commands")
    return source, receiver


def local_check(rec, weights, t, ty, tests):
    def design(z):
        return np.concatenate((np.ones_like(z[..., :1]), z, features(z, rec)), axis=-1)
    x = design(t)
    p = x.shape[2]
    z = x.reshape(-1, p)
    gram = z.T @ z + .01*np.eye(p)
    require(np.allclose(gram @ weights, z.T @ ty.reshape(-1, 5), atol=1e-10, rtol=1e-11),
            "local ridge normal equations")
    # Grouped PRESS residuals for whole held-out paths from one full-data fit.
    leverage = x @ np.linalg.inv(gram) @ x.swapaxes(-2, -1)
    deleted = np.linalg.solve(np.eye(8) - leverage, ty - x @ weights)
    return design(tests)[:, -1] @ weights, np.abs(deleted).mean()


def choices(data, seed):
    maps, coefs, notes = (json.loads(str(data[k])) for k in ("maps", "coefs", "notes"))
    maps["local_rebuild"] = json.loads(str(data["local_map"]))
    digests = {name: fingerprint(rec) for name, rec in maps.items()}
    classes = dict(affine=0, initial_i=1, initial_h=2, refit1=1, refit2=2,
                   edit_i=1, edit_h=2, reselect=2, instant12=1, reset=1, local_rebuild=2)
    old = maps["prior"]["H"]
    classes["prior"] = int(bool(old)) + int(any(row[3] != 0 for row in old))
    a = numeric(data, "a", (3, 5))

    def predict(q, name):
        return a[0] + q @ a[1:] + features(q, maps[name]) @ np.array(coefs[name]).reshape(-1, 5)

    def loss(q, y, name):
        error = abs(predict(q, name) - y)
        return .58*error.mean() + .42*error[..., -1, :].mean()

    def ident(arm, rule):
        return rule if rule in maps else arm.split("_")[0] + "_" + rule

    expected = {arm: (name, -1) for arm, name in FIXED.items()}
    extra = dict(freeze=(), edit=("edit_i", "edit_h"), refit=("refit1", "refit2"),
                 reselect=("edit_i", "reselect"), prior=("prior",))
    valid, vy = numeric(data, "valid", (2, 2, 8, 2)), numeric(data, "vy", (2, 2, 8, 5))
    for policy in ("active", "random", "full"):
        q = numeric(data, policy + "_q", (2, 2, 8, 2))
        v = numeric(data, policy + "_v", (2, 2, 8, 5))
        seq = data[policy + "_objective"]
        require(2 <= len(seq) <= 4 and np.isfinite(seq).all() and (np.diff(seq) <= 0).all(),
                f"{policy} invalid training objective")
        d, g, h = diagnose(np.vstack((q, valid)), np.vstack((v, vy)))
        note = notes[policy]
        require(note["diag"] == d, f"{policy}: diagnosis")
        same(note["level"], g, "level test")
        same(note["history"], h, "history test")
        for key, value in note["cost"].items():
            same(value, loss(valid, vy, ident(policy, key)), f"{policy} {key} validation loss")
        for method, additions in extra.items():
            arm = policy + "_" + method
            if arm in REQUIRED:
                eligible = [name for name in PARENTS + additions if classes[name] <= d]
                expected[arm] = (min(eligible, key=note["cost"].get), d)
    q, v = numeric(data, "old_q", (4, 2, 8, 2)), numeric(data, "old_v", (4, 2, 8, 5))
    require(np.array_equal(q[:2], data["active_q"]) and np.array_equal(v[:2], data["active_v"]),
            "old4 must share the first two pairs with active")
    d = diagnose(q, v)[0]
    expected["old4"] = (min(PARENTS[:d+1], key=lambda name: loss(q, v, name)), d)
    xs, xr = check_paths(data, seed, predict)
    t, ty = data["t"], numeric(data, "ty", (3, 8, 5))
    weights = json.loads(str(data["local_weights"]))
    cache = {}
    for i, arm in enumerate(data["arms"]):
        key = ident(arm, expected[arm][0])
        source = predict(xs, key if key != "local_rebuild" else "affine")
        require(np.allclose(source[:, -1], data["S"][i], atol=1e-11, rtol=1e-11),
                f"{arm} source endpoint replay")
        digest = digests[key]
        if digest not in cache:
            cache[digest] = local_check(maps[key], np.array(weights[digest]), t, ty, xr)
        pred, cv = cache[digest]
        require(np.allclose(pred, data["forced"][i], atol=1e-11, rtol=1e-11),
                f"{arm} receiver endpoint replay")
        # The local rebuild changes its map within each fold. Only the final map is stored.
        if arm != "local_rebuild":
            require(abs(data["cv"][i] - cv) < 1e-10, f"{arm} path CV")
        if arm == "local":
            same(data["cv0"], cv, "affine path CV")
    return {arm: (rule, d, classes[rule], digests[ident(arm, rule)])
            for arm, (rule, d) in expected.items()}, digests["initial_h"]


def check_arrays(data, truth, rows, mode, seed):
    require(set(truth) == {"ys", "yr"} and set(truth).isdisjoint(data), "truth/pred overlap")
    labels = data["arms"]
    require(labels.shape == (len(rows),) and labels.dtype.kind == "U"
            and set(labels.tolist()) == set(rows), "arm list mismatch")
    arms = labels.tolist()
    ys, yr = (numeric(truth, name, SHAPE) for name in ("ys", "yr"))
    s0, r0 = (numeric(data, name, SHAPE) for name in ("S0", "R0"))
    s, r, forced = (numeric(data, name, (len(arms), *SHAPE)) for name in ("S", "R", "forced"))
    reuse = numeric(data, "reuse", (len(arms),))
    cv = numeric(data, "cv", (len(arms),))
    cv0 = float(numeric(data, "cv0", ()))
    decisions, initial = choices(data, seed)
    rule, diag, selected, sha, write = (data[k] for k in ("rule", "diagnosis", "selected", "sha", "write"))
    base_s, base_r = mae(s0, ys), mae(r0, yr)
    scores = {}
    for i, arm in enumerate(arms):
        row = rows[arm]
        winner, d, cl, digest = decisions[arm]
        require((rule[i], diag[i], selected[i], sha[i]) == decisions[arm], f"{arm}: wrong offer")
        require((row["rule"], int(row["diagnosis"]), int(row["selected"]), row["sha"])
                == decisions[arm] and row["initial"] == initial, f"{arm}: offer mismatch in CSV")
        require(int(row["write"]) == write[i] == int(cl != 0 and arm != "local_rebuild"),
                f"{arm}: wrong write flag")
        same(row["cv"], cv[i], f"{arm} local CV")
        same(row["cv0"], cv0, f"{arm} baseline CV")
        take = flag(reuse[i])
        require(take == flag(row["reuse"]) == int(cl != 0 and cv[i] + .004 < cv0),
                f"{arm}: reuse decision mismatch")
        if arm in ("local", "local_rebuild") or cl == 0:
            require(np.array_equal(s[i], s0), f"{arm}: wrong source affine prediction")
        if cl == 0:
            require(np.array_equal(forced[i], r0), f"{arm}: wrong forced affine prediction")
        require(np.array_equal(r[i], forced[i] if take else r0),
                f"{arm}: received prediction differs from chosen branch")
        src, dst = mae(s[i], ys), mae(r[i], yr)
        metrics = dict(S=src, R=dst, S0=base_s, R0=base_r, forced=mae(forced[i], yr))
        for name, expected in metrics.items():
            same(row[name], expected, f"{arm} {name}")
        metrics.update(reuse=take, loop=int(improves(src, base_s) and improves(dst, base_r)),
                       harm=int(dst > base_r + 1e-10))
        for name in ("loop", "harm"):
            require(metrics[name] == flag(row[name]), f"{arm}: incorrect {name}")
        metrics["write"] = flag(row["write"])
        truth_class = (0, 2, 1)[mode]
        require(int(row["truth"]) == truth_class, f"{arm}: incorrect truth class")
        require(flag(row["strict"]) == int(metrics["loop"] and mode and d == truth_class == cl and take),
                f"{arm}: incorrect strict loop")
        require(flag(row["revised"]) == int(winner in ("edit_i", "edit_h")) and
                flag(row["newlaw"]) == int(winner == "edit_h" and digest != initial),
                f"{arm}: incorrect edit flag")
        metrics["selected_accuracy"] = int(cl == truth_class)
        if d != -1:
            metrics["diagnosis_accuracy"] = int(d == truth_class)
        scores[arm] = metrics
    return scores


def csv_index(path, fields):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, strict=True):
            key = tuple(row[k] for k in fields)
            require(key not in table, f"duplicate {key} in {path}")
            table[key] = row
    return table


def primary_limits(means):
    # Sample actual setting vectors in batches, independent of stats30's count matrix.
    nf, nj, k = means.shape
    rng = np.random.default_rng(300129)
    draws = np.empty((50_000, k))
    for start in range(0, len(draws), 1000):
        index = rng.integers(nj, size=(1000, nf, nj))
        sample = means[np.arange(nf)[:, None], index]
        draws[start:start + 1000] = sample.mean(axis=(1, 2))
    draws.sort(axis=0)
    # Linear interpolation at the 0.5 and 99.5 percentiles of 50,000 draws.
    return np.stack([.005 * draws[249] + .995 * draws[250],
                     .005 * draws[-250] + .995 * draws[-251]], axis=1)


def compare_stats(folder, cells, sizes, arms):
    out = folder / "stats"
    nf, nj, nr, _ = sizes
    meta = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    for k, expected in dict(batch=BATCHES[sizes], designs=nf, settings_per_design=nj,
                            repeats=nr, arms=len(arms), input_rows=len(cells)*len(arms),
                            seed=300129, draws=50_000, rng="PCG64", tie_tolerance=1e-12).items():
        require(meta[k] == expected, f"analysis.json: incorrect {k}")

    summary = csv_index(out / "summary.csv", ("mode", "arm"))
    dynamic, averages = {}, {}
    for arm in arms:
        fields = list(next(iter(cells.values()))[arm])
        block = np.array([[cells[key][arm][k] for k in fields]
                          for key in sorted(cells)]).reshape(*sizes, len(fields))
        dynamic[arm] = block[..., 1, fields.index("R")]
        for mode, matrix in zip(MODES, [block[..., i, :] for i in range(3)] + [block.mean(axis=3)]):
            row = summary.pop((mode, arm))
            if arm in FIXED:
                require(row["diagnosis_accuracy"] == "", f"{arm} diagnosis must be blank")
            same(row["n_pairs"], nf * nj * nr, f"{mode} {arm} n_pairs")
            for k, avg in zip(fields, matrix.reshape(-1, len(fields)).mean(0)):
                same(row[k], avg, f"{mode} {arm} {k}")
                averages[mode, arm, k] = avg
    require(not summary, "unexpected summary entries")

    fields = ("mode", "metric", "arm", "control")
    secondary = csv_index(out / "secondary.csv", fields)
    pairs = [("active_edit", ctrl) for ctrl in arms if ctrl != "active_edit"]
    pairs += [("random_edit", "random_freeze"), ("full_edit", "full_freeze")]
    for arm, ctrl in pairs:
        for mode in MODES:
            for metric in ("R", "forced", "S"):
                key = (mode, metric, arm, ctrl)
                expected = averages[mode, ctrl, metric] - averages[mode, arm, metric]
                same(secondary.pop(key)["effect"], expected, f"{key} secondary effect")
    require(not secondary, "unexpected secondary entries")

    contrasts = {}
    for ctrl in ("random_edit", "full_edit", "active_freeze"):
        contrasts["dynamic", "R", "active_edit", ctrl] = dynamic[ctrl] - dynamic["active_edit"]
    for ctrl in ("random", "full"):
        frozen = dynamic[ctrl + "_freeze"] - dynamic["active_freeze"]
        contrasts["dynamic", "R_gain", "active", ctrl] = (
            dynamic[ctrl + "_edit"] - dynamic["active_edit"] - frozen)
    table = csv_index(out / "primary.csv", fields)
    require(contrasts.keys() == table.keys(), "wrong primary contrasts")
    settings = np.stack([a.mean(axis=2) for a in contrasts.values()], axis=-1)
    limits = primary_limits(settings)
    for i, (key, a) in enumerate(contrasts.items()):
        row = table[key]
        per_design = a.mean(axis=(1, 2))
        stats = dict(effect=a.mean(), lo=limits[i, 0], hi=limits[i, 1])
        for j, v in enumerate(per_design):
            stats[f"f{j}"] = v
            stats[f"without_f{j}"] = (per_design.sum() - v) / (nf - 1)
        for prefix, values in (("", a), ("setting_", settings[..., i])):
            stats[prefix + "wins"] = (values > 1e-12).sum()
            stats[prefix + "losses"] = (values < -1e-12).sum()
            stats[prefix + "ties"] = (np.abs(values) <= 1e-12).sum()
        for field, expected in stats.items():
            same(row[field], expected, f"{key} {field}")
    return len(table)


def audit(folder):
    groups, sizes = rows_by_key(folder)
    reference = set(next(iter(groups.values())))
    require(REQUIRED == reference, f"unexpected arm set: {sorted(REQUIRED ^ reference)}")
    cells = {}
    for key, rows in groups.items():
        stem = "%d_%d_%d_%d" % key
        require(set(rows) == reference, f"{stem}: incomplete arm pairing")
        try:
            with np.load(folder / "pred" / (stem + ".npz"), allow_pickle=False) as data, \
                 np.load(folder / "raw" / (stem + ".npz"), allow_pickle=False) as truth:
                seed = (key[0], key[1], key[2] + (3201 if sizes[0] == 6 else 1201))
                cells[key] = check_arrays(dict(data), truth, rows, key[3], seed)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{stem}: {exc}") from exc
    tested = compare_stats(folder, cells, sizes, reference)
    return dict(batch=BATCHES[sizes], cells=len(cells), arms=len(reference),
                rows=sum(map(len, cells.values())), primary_contrasts=tested,
                secondary_point_estimates=(len(reference)+1)*3*len(MODES),
                nested_rebuild_cv="decision checked, fold maps not logged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=Path("."))
    print(json.dumps(audit(parser.parse_args().run_dir), sort_keys=True))
