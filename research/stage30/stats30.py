"""Frozen stage 30 analysis. Run: python -B stats30.py results.csv out_dir

Designs are fixed strata. The bootstrap samples settings within each design
with replacement. All arms, repeats and modes of a setting travel together.
Intervals describe sensitivity to the setting mix within these designs.
The development batch uses the same calculations for diagnostics only.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEED = 300129
DRAWS = 50_000
TOL = 1e-12
BATCHES = {(6, 12, 6): "main", (3, 8, 4): "development"}
MODES = {"dynamic": 1, "instant": 2, "affine": 0, "overall": None}
TRUTH = np.array([0, 2, 1])
FIXED = {"active_create", "active_instant", "active_reset", "active_before",
         "local", "local_rebuild"}
KEY = ("f", "j", "r", "mode")
METRICS = "R forced S R0 S0 reuse loop harm selected diagnosis write".split()
REQUIRED = (
    "active_edit", "random_edit", "full_edit",
    "active_freeze", "random_freeze", "full_freeze",
    "old4", "active_refit", "active_instant", "active_reset", "active_prior",
    "local", "local_rebuild", "random_refit", "full_refit", "active_reselect",
    "active_create", "active_before",
)


def load(path):
    """Require one finite observation per arm and cell of a complete batch."""
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        missing = set((*KEY, "arm", *METRICS)) - set(fields)
        if missing or len(set(fields)) != len(fields):
            raise ValueError(f"invalid or duplicate headers, missing {sorted(missing)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"wrong field count at line {reader.line_num}")
            name = row["arm"]
            if not name or name.strip() != name:
                raise ValueError(f"invalid arm at line {reader.line_num}")
            try:
                cell = tuple(int(row[k]) for k in KEY)
                values = np.array([float(row[k]) for k in METRICS])
            except ValueError as exc:
                raise ValueError(f"bad numeric field at line {reader.line_num}") from exc
            if min(cell) < 0 or cell[3] > 2 or not np.isfinite(values).all():
                raise ValueError(f"bad index or nonfinite value at line {reader.line_num}")
            cells = records.setdefault(name, {})
            if cell in cells:
                raise ValueError(f"duplicate {name} at {cell}")
            cells[cell] = values
    missing = set(REQUIRED) - set(records)
    if missing:
        raise ValueError(f"missing arms: {sorted(missing)}")
    shape = tuple(max(c[i] for cells in records.values() for c in cells) + 1
                  for i in range(3))
    if shape not in BATCHES:
        raise ValueError(f"unexpected (designs, settings, repeats): {shape}")
    arms = {}
    for name in (*REQUIRED, *sorted(set(records) - set(REQUIRED))):
        block = np.empty((*shape, 3, len(METRICS)))
        for cell in np.ndindex(*shape, 3):
            if cell not in records[name]:
                raise ValueError(f"missing {name} at {cell}")
            block[cell] = records[name][cell]
        arms[name] = dict(zip(METRICS, np.moveaxis(block, -1, 0)))
        metrics = arms[name]
        for key in ("selected", "diagnosis"):
            if key == "diagnosis" and name in FIXED:
                if not (metrics[key] == -1).all():
                    raise ValueError(f"expected no diagnosis for fixed offer {name}")
                continue
            if not np.isin(metrics[key], TRUTH).all():
                raise ValueError(f"unexpected {key} for {name}")
            metrics[key + "_accuracy"] = (metrics[key] == TRUTH).astype(float)
        for key in ("R", "S", "R0", "S0", "forced"):
            if np.any(metrics[key] < 0):
                raise ValueError(f"negative error {key} for {name}")
    return shape, arms


def bootstrap_weights(f, j):
    """Each row has j draws per stratum. Reuse it across all contrasts."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    idx = rng.integers(j, size=(DRAWS, f, j))
    idx += (np.arange(DRAWS * f) * j).reshape(DRAWS, f, 1)
    counts = np.bincount(idx.ravel(), minlength=DRAWS * f * j)
    return counts.reshape(DRAWS, f * j) / (f * j)


def mode_data(arms, mode):
    # Overall comparisons count each coupled triple once after mode averaging.
    return {name: {k: x.mean(axis=3) if mode is None else x[..., mode]
                   for k, x in metrics.items()} for name, metrics in arms.items()}


def primary(data):
    """Positive effects favor active editing or its incremental gain."""
    active = data["active_edit"]["R"]
    gain = data["active_freeze"]["R"] - active
    for control in ("random_edit", "full_edit", "active_freeze"):
        yield ("dynamic", "R", "active_edit", control), data[control]["R"] - active
    for base in ("random", "full"):
        other = data[base + "_freeze"]["R"] - data[base + "_edit"]["R"]
        yield ("dynamic", "R_gain", "active", base), gain - other


def secondary(mode, data):
    pairs = [("active_edit", name) for name in data if name != "active_edit"]
    pairs.extend([("random_edit", "random_freeze"), ("full_edit", "full_freeze")])
    for arm, control in pairs:
        for metric in ("R", "forced", "S"):
            diff = data[control][metric] - data[arm][metric]
            yield (mode, metric, arm, control), diff


def counts(x, prefix=""):
    w, l = int((x > TOL).sum()), int((x < -TOL).sum())
    return {prefix + "wins": w, prefix + "losses": l, prefix + "ties": x.size - w - l}


def contrasts(items, weights, adjusted):
    # Average repeats before resampling, then weight designs equally.
    labels, diffs = zip(*items)
    means = np.stack([x.mean(axis=2) for x in diffs], axis=-1)
    tail = .025 / 5 if adjusted else .025
    samples = weights @ means.reshape(-1, len(labels))
    limits = np.quantile(samples, [tail, 1 - tail], axis=0,
                         method="linear", overwrite_input=True)
    rows = []
    for i, (mode, metric, arm, control) in enumerate(labels):
        design = means[..., i].mean(axis=1)
        row = dict(mode=mode, metric=metric, arm=arm, control=control,
                   effect=design.mean(), lo=limits[0, i], hi=limits[1, i],
                   **counts(diffs[i]), **counts(means[..., i], "setting_"))
        if adjusted:
            row.update({f"f{k}": value for k, value in enumerate(design)})
            row.update({f"without_f{k}": np.delete(design, k).mean()
                        for k in range(len(design))})
        rows.append(row)
    return rows


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(source, out):
    shape, arms = load(source)
    f, j, r = shape
    weights = bootstrap_weights(f, j)
    tests = list(primary(mode_data(arms, 1)))
    if len(tests) != 5:
        raise ValueError("the primary family must have exactly five contrasts")
    main = contrasts(tests, weights, adjusted=True)
    summaries, extra = [], []
    for mode, index in MODES.items():
        data = mode_data(arms, index)
        for name, metrics in data.items():
            summaries.append(dict(mode=mode, arm=name, n_pairs=f*j*r,
                                  **{k: x.mean() for k, x in metrics.items()
                                     if k not in ("selected", "diagnosis")}))
        extra.extend(contrasts(secondary(mode, data), weights, adjusted=False))
    metadata = dict(
        batch=BATCHES[shape], designs=f, settings_per_design=j, repeats=r,
        arms=len(arms), input_rows=f*j*r*3*len(arms), modes=MODES,
        seed=SEED, draws=DRAWS, rng="PCG64", tie_tolerance=TOL,
        bootstrap="Resample j within fixed f. Keep all r, modes and arms together.",
        weights="Equal designs, equal settings within design, equal repeats and modes.",
        primary="Dynamic R. Five Bonferroni percentile intervals, tails 0.005 each.",
        secondary="Unadjusted 95% percentile intervals, tails 0.025 each.",
        effects="R, forced and S are errors. Effects are control minus arm.",
        truth_by_mode=TRUTH.tolist(),
        R_gain="(active_freeze - active_edit) - (control_freeze - control_edit) in R.",
        counts="Paired repeats and setting means. Overall averages modes first.",
        summaries=("Means over paired observations. Development is descriptive only. "
                   "Fixed offers have diagnosis -1 and blank diagnosis_accuracy. "
                   "selected_accuracy for these arms is the class match of a fixed offer."),
    )
    out.mkdir(parents=True, exist_ok=True)
    table(out / "primary.csv", main)
    table(out / "secondary.csv", extra)
    table(out / "summary.csv", summaries)
    (out / "analysis.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    analyze(args.results, args.out_dir)
