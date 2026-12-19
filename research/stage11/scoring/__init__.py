"""Stage 11 offline aggregation. No imports from the learner or simulator."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


GROUPS = tuple(range(16))
ROLES = ("source", "target")
POLICIES = ("shared", "active")
TRANSFER = {"recombine", "joint"}
SIGNAL = TRANSFER | {"familiar"}
KINDS = SIGNAL | {"null", "hidden"}
ACTIVE = {"old", "cwm", "scratch", "kernel", "houdini"}
SHARED = ACTIVE | {"native", "raw_h", "raw_s", "program"}
EXTRA = {"reuse", "wrong", "h_reuse", "h_wrong", "onlyreuse", "onlywrong"}
PRIMARY = (
    ("source", "cwm", "old"),
    ("source", "cwm", "scratch"),
    ("source", "cwm", "kernel"),
    ("source", "cwm", "houdini"),
    ("target", "reuse", "cwm"),
    ("target", "reuse", "wrong"),
    ("target", "reuse", "h_reuse"),
    ("target", "h_reuse", "houdini"),
)
SECONDARY = (
    ("target", "onlyreuse", "onlywrong"),
    ("target", "onlyreuse", "scratch"),
)
SEED = 110731
DRAWS = 20_000
FIELDS = ("mae", "hit", "accept", "new", "control", "seconds")


def _require(test, message):
    if not test:
        raise ValueError(message)


def _check(rows):
    """Normalize either in-memory numerical rows or csv.DictReader rows."""
    cells = defaultdict(dict)
    kinds = {}
    for i, row in enumerate(rows):
        try:
            g = float(row["group"])
            family, kind, role, policy, arm = (
                row[k] for k in ("family", "kind", "role", "policy", "arm")
            )
            values = {k: float(row[k]) for k in FIELDS}
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Incomplete or nonnumeric row {i}") from exc
        _require(g in GROUPS and kind in KINDS and role in ROLES and policy in POLICIES,
                 f"Unknown design label at row {i}")
        _require(all(isinstance(k, str) and k and k.strip() == k for k in (family, arm)),
                 f"Invalid family or arm at row {i}")
        _require(kinds.setdefault(family, kind) == kind, f"Changed kind for {family}")
        _require(all(math.isfinite(x) for x in values.values()),
                 f"Nonfinite metric at row {i}")
        _require(values["mae"] >= 0 and values["seconds"] >= 0,
                 f"Negative MAE or seconds at row {i}")
        _require(all(values[k] in (0, 1) for k in ("hit", "accept", "new")),
                 f"Nonbinary indicator at row {i}")
        c = values["control"]
        _require(c == -1 or (0 <= c <= 1 and (8 * c).is_integer()),
                 f"Control must be a fraction of eight episodes or -1 at row {i}")
        key = policy, role, family, int(g)
        _require(arm not in cells[key], f"Duplicate row for {key}, {arm}")
        cells[key][arm] = values

    _require(len(kinds) == 8 and set(kinds.values()) == KINDS and
             sum(k in SIGNAL for k in kinds.values()) == 6,
             "Require six signal families and one control of each kind")
    families = sorted(kinds)
    arms = {}
    for policy in POLICIES:
        for role in ROLES:
            available = set(cells.get((policy, role, families[0], 0), {}))
            required = ACTIVE if policy == "active" else SHARED
            if policy == "shared" and role == "target":
                required = required | EXTRA
            _require(required <= available,
                     f"Missing {policy} {role} arms {sorted(required - available)}")
            for family in families:
                for g in GROUPS:
                    key = (policy, role, family, g)
                    labels = set(cells.get(key, {}))
                    _require(labels == available,
                             f"Unbalanced {key}, differing arms {sorted(labels ^ available)}")
            arms[policy, role] = sorted(available)
    return cells, kinds, arms


def _means(items):
    # Each cell in a summary contributes one object. The design is balanced.
    valid = [r["control"] for r in items if r["control"] >= 0]
    result = dict(n=len(items), n_control=len(valid))
    for k in FIELDS:
        values = valid if k == "control" else [r[k] for r in items]
        result[k] = math.fsum(values) / len(values) if values else None
    return result


def _summaries(cells, kinds, arms):
    families = sorted(kinds)
    by_family, by_kind, overall = [], [], []
    for (policy, role), names in arms.items():
        for arm in names:
            meta = dict(policy=policy, role=role, arm=arm)
            items = {
                f: [cells[policy, role, f, g][arm] for g in GROUPS] for f in families
            }
            for f in families:
                by_family.append(dict(**meta, family=f, kind=kinds[f], **_means(items[f])))
            for kind in sorted(KINDS):
                selected = [r for f in families if kinds[f] == kind for r in items[f]]
                by_kind.append(dict(**meta, kind=kind, **_means(selected)))
            for scope, subset in (("signal", SIGNAL), ("recombine+joint", TRANSFER)):
                selected = [r for f in families if kinds[f] in subset for r in items[f]]
                overall.append(dict(**meta, scope=scope, **_means(selected)))
    return by_family, by_kind, overall


def _contrasts(plan, cells, kinds, indices):
    selected = sorted(f for f, k in kinds.items() if k in TRANSFER)
    tail = 0.025 / len(plan)
    result = []
    for i, (role, left, right) in enumerate(plan, 1):
        def group_mae(arm):
            return np.array([
                math.fsum(cells["shared", role, f, g][arm]["mae"] for f in selected)
                / len(selected) for g in GROUPS
            ])
        a, b = group_mae(left), group_mae(right)
        diff = a - b
        # Same groups for every arm, mechanism, role and contrast. No BLAS or workers.
        draws = diff[indices].mean(axis=1)
        lo, hi = np.quantile(draws, [tail, 1 - tail], method="linear")
        result.append(dict(id=i, role=role, left=left, right=right, n_groups=len(GROUPS),
                           n_families=len(selected), n_objects=len(GROUPS) * len(selected),
                           mae_left=float(a.mean()), mae_right=float(b.mean()),
                           diff=float(diff.mean()), lo=float(lo), hi=float(hi), win=int(hi < 0)))
    return result


def analyze(rows, outdir):
    """Validate and summarize a complete run. Return all tables and audit metadata."""
    cells, kinds, arms = _check(rows)
    by_family, by_kind, overall = _summaries(cells, kinds, arms)
    indices = np.random.default_rng(SEED).integers(0, len(GROUPS), size=(DRAWS, len(GROUPS)))
    tables = dict(primary=_contrasts(PRIMARY, cells, kinds, indices),
                  secondary=_contrasts(SECONDARY, cells, kinds, indices),
                  families=by_family, kinds=by_kind, overall=overall)
    audit = dict(n_rows=sum(map(len, cells.values())), n_groups=len(GROUPS),
                 families=dict(sorted(kinds.items())),
                 arms={f"{p}/{r}": labels for (p, r), labels in arms.items()},
                 seed=SEED, draws=DRAWS, numpy=np.__version__, quantile="linear",
                 resample="paired whole groups", metric="MAE left minus right (mm)",
                 contrast_policy="shared", contrast_kinds=sorted(TRANSFER),
                 familywise_alpha=0.05, primary_m=len(PRIMARY), secondary_m=len(SECONDARY))
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True, parents=True)
    for name, records in tables.items():
        with (outdir / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (outdir / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    return dict(**tables, audit=audit)
