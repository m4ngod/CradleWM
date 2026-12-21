"""Exploratory 11-B Auto minus Serial contrast from published target scores."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "release13/public/research/stage11/results"
if not BASE.is_dir():
    BASE = ROOT / "stage11/results"


def compare():
    groups = range(16, 48)
    families = ("slider", "backlash", "exchange", "valve")
    arms = ("auto", "serial")
    records = {}
    with (BASE / "b_objects.csv").open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["role"] != "target" or row["arm"] not in arms or row["kind"] == "null":
                continue
            key = (int(row["group"]), row["family"], row["arm"])
            if key in records:
                raise ValueError(f"Duplicate observation: {key}")
            records[key] = row
    if set(records) != {(g, k, a) for g in groups for k in families for a in arms}:
        raise ValueError("Expected one record per group, designated family and arm")
    data = np.array([[[float(records[g, k, a]["mae"]) for k in families]
                      for g in groups] for a in arms])
    if not np.isfinite(data).all():
        raise ValueError("Non-finite absolute error")
    means = data.mean(axis=2)
    with (BASE / "b_means.csv").open(newline="", encoding="utf8") as f:
        published = {r["arm"]: float(r["mae"]) for r in csv.DictReader(f)
                     if r["role"] == "target"}
    np.testing.assert_allclose(means.mean(axis=1), [published[a] for a in arms],
                               rtol=0, atol=1e-14)
    diff = means[0] - means[1]
    idx = np.random.default_rng(141101).integers(0, len(groups), (20000, len(groups)))
    interval = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
    equal = np.array([[records[g, k, "auto"]["hash"] == records[g, k, "serial"]["hash"]
                       for k in families] for g in groups])
    if np.any(equal & (data[0] != data[1])):
        raise ValueError("Equal predictions have different reported scores")
    return {
        "target_mae_mm": dict(zip(arms, means.mean(axis=1).tolist())),
        "auto_minus_serial_mm": float(diff.mean()),
        "exploratory_unadjusted_paired_95pct_mm": interval.tolist(),
        "bootstrap": {"seed": 141101, "draws": 20000, "unit": "whole four-target group"},
        "auto_group_wins": [g for g, d in zip(groups, diff) if d < 0],
        "auto_group_losses": [g for g, d in zip(groups, diff) if d > 0],
        "tied_groups": [g for g, d in zip(groups, diff) if d == 0],
        "identical_target_prediction_vectors": int(equal.sum()),
        "target_count": int(equal.size),
        "different_target_vectors": [
            {"group": g, "family": k, "auto_minus_serial_mm": float(data[0,i,j]-data[1,i,j])}
            for i, g in enumerate(groups) for j, k in enumerate(families) if not equal[i, j]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
