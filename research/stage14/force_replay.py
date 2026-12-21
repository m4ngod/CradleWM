"""Post hoc Stage 14 transfer diagnostic. Only the active, eligible subset.

Replay the target measurements and substitute a single source-structure
proposal for the validation tournament. Refit weights on the original 48
observations. Compare its raw error and its 16-observation reviewed error
to the published cold forecast. No original fit or primary result is edited.
"""
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from baselines import incumbent
from cwm14 import Formula, columns, depth, regress
from lock14 import evidence

RESULTS = Path(__file__).resolve().parent / "results"


def tasks():
    frozen = json.loads((RESULTS / "inputs.json").read_text("utf8"))
    assert frozen == {"learner": evidence(), "exam": evidence(exam=True)}
    logs = [json.loads(t) for t in (RESULTS / "decisions.jsonl").read_text("utf8").splitlines()]
    index = {tuple(x["index"]): x for x in logs}
    with (RESULTS / "scores.csv").open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == len(index) == len(logs) == 320
    for row in rows:
        if row["role"] != "target" or row["policy"] != "active":
            continue
        g, j = int(row["group"]), int(row["mechanism"])
        source = index[g, j, "source", "active"]["cwm"]
        assert source["accepted"] == bool(int(row["source_present"]))
        if source["accepted"]:
            yield g, j, source, index[g, j, "target", "active"], row


def replay(task):
    from exam14 import make
    g, j, source, log, row = task
    family, _, sensor = make(g)[j]
    assert family == row["family"]
    rng = np.random.default_rng([14261220, g, j, 1])
    x = rng.uniform(-1, 1, (464, 8, 3))
    noise = rng.normal(0., .35 * np.sqrt(2), 208)
    ids = log["requested"]
    assert len(set(ids)) == len(ids) == 64 and all(0 <= k < 192 for k in ids[:48])
    assert ids[48:] == list(range(192, 208))

    def read(indices):
        return np.array([sensor(x[i:i+1])[0] + noise[i] for i in indices])

    X, y, rx = x[ids[:48]], read(ids[:48]), x[192:208]
    keys = Formula.restore(source["program"]).keys
    z = columns(X, keys)
    level = max(depth(e) for _, e in keys)
    assert source["composite"] == (level >= 2)
    first = regress(z[:36], y[:36], keys)
    score = (np.mean((first(X[36:]) - y[36:]) ** 2) + .012 * len(keys)
             + .015 * sum(depth(e) for _, e in keys))
    cold_score = log["cold"]["score"]
    selected = bool(score < cold_score)  # earlier cold proposals win exact ties
    assert selected == (log["cwm"]["tag"] == "reuse")
    forced = regress(z, y, keys)
    old = incumbent.fit(X, y).full
    cold = Formula.restore(log["cold"]["program"])
    p, b, c = forced(rx), old(rx), cold(rx)
    review = read(ids[48:])
    eligible = incumbent.duel(b, np.zeros(16), review)
    assert eligible == log["prior"]["accepted"]
    fallback = b if eligible else np.zeros(16)
    passed = incumbent.duel(p, fallback, review)
    cold_passed = incumbent.duel(c, fallback, review)
    assert cold_passed == log["cold"]["accepted"]

    tx = x[208:]
    base_pred = old(tx) if eligible else np.zeros(256)
    raw_pred = forced(tx)
    cold_pred = cold(tx) if cold_passed else base_pred
    truth = sensor(tx)

    def mae(pred):
        return float(np.mean(np.abs(pred - truth)))

    base, raw, ref = mae(base_pred), mae(raw_pred), mae(cold_pred)
    guarded = raw if passed else base
    np.testing.assert_allclose([base, ref, guarded if selected else ref],
                               [float(row[k]) for k in ("old", "cold", "cwm")],
                               atol=1.e-10, rtol=1.e-10)

    def margin(mae):
        return int(mae <= min(.90 * ref, ref - .05))

    return dict(group=g, mechanism=j, family=family, depth=level,
                source_selected=int(selected), source_score=score, cold_score=cold_score,
                reviewed_accept=int(passed), cold_accept=int(cold_passed),
                old=base, raw=raw, cold=ref, reviewed=guarded,
                raw_minus_cold=raw-ref, reviewed_minus_cold=guarded-ref,
                raw_margin=margin(raw), accepted_margin=int(passed and margin(guarded)))


def main(workers=6):
    if not __debug__:
        raise RuntimeError("Enable assertions for replay checks")
    subset = list(tasks())
    assert len(subset) == len({(a, b) for a, b, *_ in subset}) == 25
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(replay, subset))
    for label, items in [("eligible", records), ("deep", [r for r in records if r["depth"] >= 2])]:
        print(label, len(items), "targets")
        for field in ("source_selected", "reviewed_accept", "raw_margin", "accepted_margin"):
            print(field, sum(r[field] for r in items))
        for field in ("raw", "cold", "reviewed", "raw_minus_cold", "reviewed_minus_cold"):
            print(field, np.mean([r[field] for r in items]))
    with (RESULTS / "replay.csv").open("w", encoding="utf8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
