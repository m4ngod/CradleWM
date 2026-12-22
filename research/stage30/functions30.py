"""Post hoc function checks on sealed acquisition records. No endpoint data.

Run with python -B functions30.py runs/main (or runs/dev). Prints JSON.
Only previously observed commands are used for the memory witnesses.
The nested receiver audit uses calibration commands and local training data.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

EPS = 1e-9
POLICIES = ("active", "random", "full")
MODES = ("affine", "dynamic", "instantaneous")


def memory(commands, H, theta=None):
    """Return history contributions only. Each command path starts at rest."""
    H = np.asarray(H, dtype=float)
    base = H[:, 3].copy()
    beta = np.zeros(len(H))
    if theta is not None:
        base += theta[:, 0]
        beta = theta[:, 1]
    v = np.maximum(np.einsum("ptd,kd->ptk", commands, H[:, :2]) - H[:, 2], 0)
    drive = v.copy()
    drive[:, :, H[:, 4] == 2] **= 2
    sat, lag = H[:, 5] == 1, H[:, 5] == 2
    history = np.empty_like(drive)
    prev = np.zeros_like(drive[:, 0])
    for t in range(commands.shape[1]):
        rate = np.clip(base + beta * np.tanh(v[:, t]), -.98, .98)
        fresh = drive[:, t].copy()
        current = fresh + rate * prev
        current[:, sat] = np.tanh(current[:, sat] * 1.7)
        fresh[:, sat] = np.tanh(fresh[:, sat] * 1.7)
        history[:, t] = current - fresh
        history[:, t, lag] = prev[:, lag]
        prev = current
    return history


def witnesses(x, q, parent, edited):
    paths = np.concatenate((x, q.reshape(4, 8, 2)))
    theta = np.asarray(edited["theta"], float)
    if theta.shape != (6, 2) or paths.shape != (14, 8, 2):
        raise ValueError("Unexpected recurrence or path shape")
    constant = theta.copy()
    constant[:, 1] = 0.
    y = memory(paths, edited["H"], theta)
    y0 = memory(paths, edited["H"], constant)
    yp = memory(paths, parent["H"])
    if not all(np.isfinite(z).all() for z in (y, y0, yp, theta)):
        raise ValueError("Nonfinite recurrence")
    diff = np.abs(y - y0)
    nz = theta[:, 1] != 0.
    formation = diff[:10].max((0, 1)) > EPS
    challenge = diff[10:].max((0, 1)) > EPS
    changed = nz & (formation | challenge)
    # Each changed column must differ somewhere from every parent column.
    distances = np.abs(y[..., :, None] - yp[..., None, :]).max((0, 1))
    novel = changed & (distances.min(1) > EPS)
    return dict(proposed=1, nonzero_beta=int(nz.any()),
                formation_effect=int(formation.any()), challenge_effect=int(challenge.any()),
                beta_effect=int(changed.any()), parent_difference=int(np.max(abs(y - yp)) > EPS),
                witnessed=int(novel.any()), nonzero_coordinates=int(nz.sum()),
                changed_coordinates=int(changed.sum()), witnessed_coordinates=int(novel.sum()))


def local_dictionary(u, t):
    """Construct fixed bases from command support alone, without any readings."""
    knots, bank = [], []
    laws = [(a, p, 0) for a in (-.55, .45, .8, .96) for p in (1, 2)]
    laws += [(a, 1, kind) for a in (.4, .8, .98) for kind in (1, 2)]
    for angle in np.arange(12) * 2 * np.pi / 12:
        axis = np.array([np.cos(angle), np.sin(angle)])
        support = (u.reshape(-1, 2) @ axis).max()
        for frac in (0., .25, .5, .7):
            cut = support + (abs(axis).sum() - support) * frac
            knots.append((*axis, cut, -.55, 1., 0.))
            bank.extend((*axis, cut, *law) for law in laws)
    K, H = np.array(knots), np.array(bank)
    z = np.maximum(t @ K[:, :2].T - K[:, 2], 0.)
    instant = [z, z*z, z*z*z, np.sqrt(z)]
    instant.extend(np.tanh(c*z) for c in (.5, 1., 1.7, 2.5, 4., 8.))
    instant.extend(z/(1+c*z) for c in (.25, .5, 1., 2., 4., 8.))
    return K, H, np.stack(instant, axis=-1).reshape(3, 8, 768), memory(t, H)


def six(candidates, residual, fixed):
    """Ridge gains after projecting out fixed and previously selected columns."""
    ids = []
    norms = .01 + (candidates**2).sum(0)
    rhs = candidates.T @ residual
    for _ in range(6):
        design = np.column_stack((fixed, candidates[:, ids]))
        n = design.shape[1]
        num, den = rhs, norms
        if n:
            q = np.linalg.qr(np.vstack((design, .1*np.eye(n))))[0][:len(design)]
            projection = q.T @ candidates
            num = rhs - projection.T @ (q.T @ residual)
            den = norms - (projection**2).sum(0)
        gains = (num**2).sum(1) / den
        gains[ids] = -np.inf
        ids.append(int(np.argmax(gains)))
    return np.array(ids)


def check_rebuild(u, t, ty, recorded):
    """Re-select in each training fold. Only the fold mean is in the ledger."""
    K, H, instant, hist = local_dictionary(u, t)
    affine = np.concatenate((np.ones((3, 8, 1)), t), axis=2)
    losses = []
    for omit in range(4):  # Last iteration reconstructs the full local map.
        train = np.arange(3) != omit
        A = affine[train].reshape(-1, 3)
        Y = ty[train].reshape(-1, 5)
        coef = np.linalg.lstsq(np.vstack((A, np.sqrt(.008)*np.eye(3))),
                              np.vstack((Y, np.zeros((3, 5)))), rcond=None)[0]
        residual = Y - A @ coef
        G = instant[train].reshape(len(A), -1)
        g = six(G, residual, G[:, :0])
        h = six(hist[train].reshape(len(A), -1), residual, G[:, g])
        if omit == 3:
            same = (recorded["kind"] == "history" and recorded["theta"] is None
                    and np.array_equal(g, recorded["ids"])
                    and np.array_equal(K[g//16], recorded["knots"])
                    and np.array_equal(H[h], recorded["H"]))
            return float(np.mean(losses)), same
        design = np.concatenate((affine, instant[..., g], hist[..., h]), axis=2)
        X = design[train].reshape(-1, 15)
        w = np.linalg.solve(X.T @ X + .01*np.eye(15), X.T @ Y)
        losses.append(np.abs(design[omit] @ w - ty[omit]).mean())


def audit(root):
    if not (root / "predictions.lock").is_file():
        raise ValueError("Missing prediction lock")
    shape = {"dev": (3, 8, 4, 3), "main": (6, 12, 6, 3)}[root.name]
    counts = {policy: {m: Counter() for m in (*MODES, "all")} for policy in POLICIES}
    cv_max = 0.
    checks = Counter(records=0, folds=0, cv_mean_mismatches=0, map_mismatches=0,
                     selected_map_mismatches=0, decision_mismatches=0)
    examples = []
    for job in np.ndindex(*shape):
        fn = root / "pred" / ("_".join(map(str, job)) + ".npz")
        with np.load(fn, allow_pickle=False) as a:
            x, maps = a["x"], json.loads(str(a["maps"]))
            index = {name: i for i, name in enumerate(a["arms"])}
            rule, sha, reuse, diagnosis = a["rule"], a["sha"], a["reuse"], a["diagnosis"]
            cv, cv0 = a["cv"], float(a["cv0"])
            for policy in POLICIES:
                i = index[policy + "_edit"]
                edited = maps[policy + "_edit_h"]
                row = witnesses(x, a[policy + "_q"], maps["initial_h"], edited)
                eligible = int(diagnosis[i] == 2)
                selected = int(rule[i] == "edit_h")
                used = selected * int(reuse[i])
                if selected:
                    code = json.dumps(edited, sort_keys=True, separators=(",", ":")).encode()
                    checks["selected_map_mismatches"] += int(hashlib.sha256(code).hexdigest() != sha[i])
                    checks["decision_mismatches"] += int(not eligible or used != (cv[i]+.004 < cv0))
                for name, flag in (("eligible", eligible), ("selected", selected), ("used", used)):
                    row[name] = flag
                    row[name+"_witnessed"] = flag * row["witnessed"]
                counts[policy][MODES[job[-1]]].update(row)
                counts[policy]["all"].update(row)
                if not row["witnessed"]:
                    examples.append([fn.name, policy, row["nonzero_beta"], row["beta_effect"]])
            mean, same = check_rebuild(a["u"], a["t"], a["ty"], json.loads(str(a["local_map"])))
            j = index["local_rebuild"]
            delta = float(abs(mean - cv[j]))
            if not np.isfinite(delta):
                raise ValueError(f"Nonfinite local CV in {fn.name}")
            cv_max = max(cv_max, delta)
            checks.update(records=1, folds=3, cv_mean_mismatches=int(delta > EPS),
                          map_mismatches=int(not same),
                          decision_mismatches=int(reuse[j] != (mean+.004 < cv0)))
    print(json.dumps(dict(group=root.name, tolerance=EPS, counts=counts, checks=checks,
                          max_abs_rebuild_cv_mean_difference=cv_max,
                          unwitnessed_file_policy_nonzero_effect=examples), indent=2))
    return int(any(n for key, n in checks.items() if key.endswith("_mismatches")))


if __name__ == "__main__":
    sys.exit(audit(Path(sys.argv[1])))
