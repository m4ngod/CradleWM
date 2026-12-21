"""Retrospective positive control for the 32 historical Stage 19 challenges.

PRIVILEGED INFORMATION: the identity of each simulator, its true hidden-state
recurrence, its parameters, and a hand-designed feature map are supplied.
Only the one-step sensor transition coefficients are learned from the original
noisy traces. This script never participates in learner training or selection.
Meeting the numerical targets here is not an autonomous discovery. The results
do not establish identifiability from the paid observations alone.

Run with python -B privileged.py. Requires Python and NumPy only.
"""
from pathlib import Path
import csv
import importlib.util
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "history"
OUTPUT = ROOT / "results" / "privileged.csv"
PENALTY = 0.08


def fixture(u, g):
    """True pilot, detent and compliant seat, including nonzero reset."""
    drag = 1.0 + 0.045 * ((3 * g) % 8 - 3.5)
    scale = 1.0 + 0.035 * (g - 3.5)
    pilot = np.zeros(len(u))
    seat = stop = pilot - 1
    for x, y in u.transpose(1, 2, 0):
        pilot = (1 - 0.32 * drag) * pilot + 0.92 * x - 0.62 * y
        stop = np.where(pilot > 0.74 * scale, 1.0,
                        np.where(pilot < -0.66 * scale, -1.0, stop))
        seat = seat + 0.52 * (stop - seat)
        yield np.column_stack((x, y, seat, seat * seat))


def cartridge(u, g):
    """True feed transformations, diverter pilot, tail and bistable gate."""
    s = (g % 3 - 1) * 0.065
    t = 0.055 if g % 2 else -0.055
    pilot = tail = np.zeros(len(u))
    gate = np.zeros(len(u), dtype=bool)
    for x, y in u.transpose(1, 2, 0):
        inlet = np.tanh(1.17 * x + 0.31 * y)
        purge = np.tanh(1.24 * y - 0.23 * x)
        pilot = (0.46 + s) * pilot + (0.54 - s) * inlet
        tail = 0.82 * tail + 0.18 * pilot
        signal = pilot - 0.63 * tail + 0.16 * purge
        gate = np.where(gate, signal > -0.19 + t, signal > 0.21 + t)
        yield np.column_stack((inlet, purge, inlet * gate, purge * gate, gate))


def grains(u, g):
    """True four interacting grain states and saturated effective fields."""
    r = (g - 3.5) / 3.5
    s = (((g * 3) % 8) - 3.5) / 3.5
    axes = np.array([0.08, 1.05, 1.94, 2.55]) + 0.16 * s
    ex, ey = np.cos(axes), np.sin(axes)
    coercive = np.array([0.32, 0.51, 0.61, 0.76]) * (1 + 0.10 * r)
    bonds = np.array([0.14, -0.10, 0.14, -0.10])
    m = np.broadcast_to([1., -1., 1., -1.], (len(u), 4))
    for x, y in u.transpose(1, 2, 0):
        local = x[:, None] * ex + y[:, None] * ey
        local += np.roll(bonds, 1) * np.roll(m, 1, axis=1) + bonds * np.roll(m, -1, axis=1)
        m = np.where(local > coercive, 1., np.where(local < -coercive, -1., m))
        bx = 0.42 * np.sum(m * ex, axis=1)
        by = 0.42 * np.sum(m * ey, axis=1)
        yield np.column_stack((np.tanh(0.81 * x + bx), np.tanh(0.94 * y + by)))


def foils(u, g):
    """True incidence filters, cavity switches and wake memory."""
    k = (2 * g - 7) / 7.0
    onset, release = 0.49 + 0.05 * k, 0.16 - 0.025 * k
    a = 0.63 + 0.045 * k
    angle, wake = np.zeros((2, len(u), 2))
    dry = np.zeros_like(angle, dtype=bool)
    for cmd in u.transpose(1, 0, 2):
        angle = a * angle + (1.0 - a) * 1.57 * cmd
        mag = np.abs(angle)
        dry = (mag >= onset) | (dry & (mag > release))
        wake = 0.64 * wake + 0.36 * dry
        yield np.column_stack((angle, mag, wake, angle * wake))


TRUE_UPDATES = {"a": fixture, "b": cartridge, "c": grains, "d": foils}


def design(panel, h, previous):
    """Hand-selected regressors specific to the corresponding simulator."""
    constant = np.ones(len(previous))
    if panel == "a":
        return np.column_stack((constant, h, previous, h[:, 2:3] * previous,
                                h[:, 3:4] * previous))
    if panel == "b":
        return np.column_stack((constant, h, previous, h[:, 4:] * previous))
    if panel == "c":
        z = np.column_stack((h, previous[:, :2]))
        i, j = np.triu_indices(z.shape[1])
        return np.column_stack((constant, z, z[:, i] * z[:, j]))
    if panel == "d":
        return np.column_stack((constant, h, previous))
    raise ValueError(panel)


def fit(panel, g, reset, u, y):
    # Train with the measured predecessor at each step. No clean response is used.
    prior = np.empty_like(y)
    prior[:, 0] = reset
    prior[:, 1:] = y[:, :-1]
    hidden = np.stack(list(TRUE_UPDATES[panel](u, g)), axis=1)
    x = design(panel, hidden.reshape(-1, hidden.shape[-1]), prior.reshape(-1, 5))
    return np.linalg.solve(x.T @ x + PENALTY * np.eye(x.shape[1]), x.T @ y.reshape(-1, 5))


def predict(panel, g, reset, weights, u):
    # Free run. Inputs and the paid reset estimate are the only observations.
    pred = np.tile(reset, (len(u), 1))
    for h in TRUE_UPDATES[panel](u, g):
        pred = design(panel, h, pred) @ weights
    return pred


def simulator(panel, g):
    spec = importlib.util.spec_from_file_location(
        "historical_panel_" + panel, HISTORY / ("panel_" + panel + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make(g)[6]


def evaluate(row):
    sid, panel = row["stream"], row["panel"]
    g = int(sid[1:])
    assert sid[0] == panel and row["policy"] == "active"
    assert row["role"] == "C" and int(row["visit"]) == 6 and int(row["n"]) == 12
    with np.load(HISTORY / "obs" / (sid + ".npz"), allow_pickle=False) as obs:
        reset = obs["6r"].mean(axis=0)
        u, y = obs["6u"], obs["6y"]
    assert u.shape == (12, 8, 2) and y.shape == (12, 8, 5)
    coef = fit(panel, g, reset, u, y)
    result = dict(panel=panel, stream=sid, role="C", visit=6, n=len(u),
                  privileged_features=TRUE_UPDATES[panel].__name__,
                  fit_coefficients=coef.size, penalty=PENALTY,
                  threshold=float(row["threshold"]), old=float(row["old"]),
                  cwm19_8=float(row["cwm8"]), cwm19_32=float(row["cwm32"]))
    device = simulator(panel, g)
    for horizon in (8, 32):
        # Identical to protocol19.test(panel,g,6,horizon).
        rng = np.random.default_rng([192380, ord(panel), g, 6, 91, horizon])
        commands = rng.uniform(-1., 1., (128, horizon, 2))
        prediction = predict(panel, g, reset, coef, commands)
        truth = device(commands)
        assert np.isfinite(prediction).all() and prediction.shape == truth.shape == (128, 5)
        result["privileged" + str(horizon)] = float(np.abs(prediction - truth).mean())
        if horizon == 8:
            threshold = 0.20 * max(0.1, float(np.sqrt(np.mean((truth - truth.mean(0)) ** 2))))
            np.testing.assert_allclose(threshold, result["threshold"], atol=1e-12, rtol=0)
    error, old = result["privileged8"], result["old"]
    result["passes_precision"] = int(error <= result["threshold"])
    result["passes_margin"] = int(error <= min(0.9 * old, old - 0.05))
    result["passes_numeric_only"] = result["passes_precision"] * result["passes_margin"]
    return result


def main():
    with (HISTORY / "old.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [evaluate(row) for row in csv.DictReader(f)]
    assert len(rows) == 32 and {v["stream"] for v in rows} == {
        c + str(g) for c in TRUE_UPDATES for g in range(8)}
    print("Privileged positive control only. No autonomous discovery claims.")
    for group in ("a", "b", "c", "d", "abcd"):
        part = [v for v in rows if v["panel"] in group]
        averages = [np.mean([v[k] for v in part]) for k in
                    ("privileged8", "privileged32", "threshold", "old")]
        passed = sum(v["passes_numeric_only"] for v in part)
        print(group, "MAE8, MAE32, precision, old", *(f"{x:.7f}" for x in averages),
              "numerical targets", f"{passed}/{len(part)}")
    with OUTPUT.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
