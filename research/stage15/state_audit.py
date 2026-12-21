"""Post hoc A diagnostics. Rebuild extra/state_audit.csv with python -B state_audit.py.

Nothing here trains the entrant or changes a scored forecast. Rows are overlapping
summaries, not independent observations. Each device-condition has 256 held-out
histories per horizon, with five simultaneous terminal readings per history.
Only the sensor outputs are consulted, never the simulator's internal state.
Two privileged controls project noiseless readings through the *source* sensor
inverse, either at reset or immediately before the final step. The latter is
teacher forcing, not feasible under the primary open-loop scoring protocol.

correct_set compares which modules changed, not their fitted parameters.
guided uses the true subset but still has to reuse the estimated modules.
"""
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from cwm15 import World, combine, recall
from exam_a import make
from lock15 import check
from run15 import Meter


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "a"
PARTS = ("law", "state", "sensor")


def read(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def mae(x, y):
    return float(np.mean(np.abs(x - y)))


def verify(pred, y, row, key):
    err = mae(pred, y)
    np.testing.assert_allclose(err, float(row[key]), atol=1e-10, rtol=1e-10)
    return err


def test_input(g, j, branch, h):
    rng = np.random.default_rng([150011, g, j, branch, 3, h])
    return rng.uniform(-1, 1, (256, h, 2))


def state_case(g, j, f, src, cur, row, h):
    # Restrict only in the explicit "diagnosed" summary. Keep all 64 elsewhere.
    zero = np.zeros((1, 0, 2))
    y0 = f(zero, state=True)
    oracle = replace(src, state=tuple(src.sensor.inverse(y0)[0].tolist()))
    u = test_input(g, j, 1, h)
    y = f(u, state=True)
    deployed = cur.predict(u)
    actual = verify(deployed, y, row, "model" + str(h))
    frozen = verify(src.predict(u), y, row, "frozen" + str(h))
    cold = float(row["cold" + str(h)])
    # Holding the source law and sensor fixed, correct only the reset estimate.
    z = np.tile(oracle.state, (len(u), 1))
    clipped = np.zeros(len(u), bool)
    for a in u.transpose(1, 0, 2):
        z = src.law(z, a)
        clipped |= (np.abs(z) >= 15.).any(axis=1)
    privileged_reset = src.sensor(z)
    np.testing.assert_allclose(privileged_reset, oracle.predict(u), rtol=1e-10, atol=1e-10)
    # Inject an additional noiseless observation after the first h-1 actions.
    prefix = f(u[:, :-1], state=True)
    last = src.sensor(src.law(src.sensor.inverse(prefix), u[:, -1]))
    assert int(row["right"]) == int(row["cause"] == "state")
    if int(row["right"]):
        assert src.law.key == cur.law.key and src.sensor == cur.sensor
    return dict(device=row["device"], correct=int(row["right"]), model=actual,
                reset_mae=mae(cur.predict(zero), y0), projected_reset_mae=mae(oracle.predict(zero), y0),
                with_noiseless_reset=mae(privileged_reset, y), with_noiseless_prefix=mae(last, y),
                cold=cold, frozen=frozen, beat_cold=int(actual < cold), beat_frozen=int(actual < frozen),
                reset_oracle_clipped=int(clipped.sum()))


def mixed_case(g, j, f, src, encounters, row):
    # Reconstruct the exact model choice on each previously unseen combination.
    flags = tuple(k in row["truth"].split("+") for k in PARTS)
    assert sum(flags) == int(row["n"]) >= 2
    order = np.random.default_rng([150011, g, j, 8]).permutation(4)
    sequence = [encounters[(("keep",) + PARTS)[i]] for i in order]
    bank = combine(src, sequence)
    query = Meter(lambda a: f(a, *flags), [150011, g, j, 9, 0], 6)
    chosen = recall(query, bank, [150011, g, j, 9, 1])
    guided = World(*(getattr(encounters[k][0] if k in row["truth"].split("+") else src, k)
                     for k in PARTS))
    changed = "+".join(k for k in PARTS if chosen.keys()[k] != src.keys()[k]) or "keep"
    assert query.used == 6 and row["choice"] == changed
    assert int(row["correct_set"]) == int(changed == row["truth"])
    for h in (8, 32):
        u = test_input(g, j, 9, h)
        y = f(u, *flags)
        actual = verify(chosen.predict(u), y, row, "model" + str(h))
        known = verify(guided.predict(u), y, row, "guided" + str(h))
        yield h, dict(device=row["device"], correct=int(row["correct_set"]), model=actual,
                      guided=known, whole=float(row["whole" + str(h)]),
                      frozen=float(row["frozen" + str(h)]), guided_minus_model=known - actual,
                      has_state=int(flags[1]), same_parameters=int(chosen.keys() == guided.keys()))


def aggregate(kind, h, rows):
    by_family = sorted({r["device"] for r in rows})
    subsets = [("all", rows), ("correct", [r for r in rows if r["correct"]]),
               ("incorrect", [r for r in rows if not r["correct"]])]
    subsets += [(k, [r for r in rows if r["device"] == k]) for k in by_family]
    if kind == "combination":
        state = [r for r in rows if r["has_state"]]
        subsets += [("with_state", state), ("without_state", [r for r in rows if not r["has_state"]])]
        subsets += [(k + "_with_state", [r for r in state if r["device"] == k]) for k in by_family]
    for label, sample in subsets:
        out = dict(case=kind, horizon=h, subset=label, n_cases=len(sample),
                   n_paths=len(sample) * 256, n_correct=sum(r["correct"] for r in sample))
        for key in sample[0]:
            if key in ("device", "correct", "has_state"):
                continue
            if key in ("beat_cold", "beat_frozen", "same_parameters", "reset_oracle_clipped"):
                out["n_" + key] = sum(r[key] for r in sample)
            else:
                out[key] = float(np.mean([r[key] for r in sample]))
        if kind == "state":
            out["reset_oracle_clip_rate"] = out["n_reset_oracle_clipped"] / out["n_paths"]
        else:
            out["contribution_to_all_guided_minus_model"] = out["guided_minus_model"] * len(sample) / len(rows)
        yield out


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert json.loads((DATA / "inputs.json").read_text()) == {"learner": check(), "exam": check("a")}
    programs = {tuple(x["index"]): x["fit"] for x in
                map(json.loads, (DATA / "programs.jsonl").read_text(encoding="utf8").splitlines())}
    assert len(programs) == 320
    states = {(int(r["group"]), int(r["slot"])): r for r in read("scores.csv") if r["truth"] == "state"}
    mixed = [r for r in read("combined.csv") if int(r["n"]) >= 2]
    assert len(states) == 64 and len(mixed) == 256
    aggregate_rows = {("state", 8): [], ("state", 32): [], ("combination", 8): [], ("combination", 32): []}
    for g in range(16):
        for j, (name, simulate) in enumerate(make(g)):
            row = states[g, j]
            assert name == row["device"]
            src = World.restore(programs[g, j, "source"]["export"])
            encounters = {}
            for k in ("keep",) + PARTS:
                log = programs[g, j, k]
                encounters[k] = (World.restore(log["export"]), log)
            for h in (8, 32):
                aggregate_rows["state", h].append(
                    state_case(g, j, simulate, src, encounters["state"][0], row, h))
            cases = [r for r in mixed if (int(r["group"]), int(r["slot"])) == (g, j)]
            assert len(cases) == 4
            for r in cases:
                for h, vals in mixed_case(g, j, simulate, src, encounters, r):
                    aggregate_rows["combination", h].append(vals)
    out = [row for key, values in aggregate_rows.items() for row in aggregate(*key, values)]
    fields = list(dict.fromkeys(k for row in out for k in row))
    target = ROOT / "extra" / "state_audit.csv"
    target.parent.mkdir(exist_ok=True)
    with target.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print("Verified 64 state and 256 combination cases at both horizons.")
    for r in out:
        if r["subset"] in ("all", "correct", "incorrect"):
            print(r["case"], r["horizon"], r["subset"], r["n_cases"], r["model"],
                  r.get("with_noiseless_reset", r.get("guided")))


if __name__ == "__main__":
    main()
