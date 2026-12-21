"""Stage 15 coupling check. Run python -B check_equivalence.py from any cwd."""
import os
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import numpy as np
from ambiguity import make
from cwm15 import learn

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"controls"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fit(f, g, cause_index, parent=None):
    # Deliberately exclude anchor status and a/b identity from all RNG seeds.
    stage = int(parent is not None)
    seed = 1501000 + 100*g + 10*cause_index + stage
    rng = np.random.default_rng([1501001, g, cause_index, stage])
    histories = []
    noisy = []
    budget = 48 if stage else 192

    def observe(actions):
        if len(histories) >= budget:
            raise RuntimeError("Exceeded vector measurement budget")
        histories.append(actions.copy())
        y = f(actions)+rng.normal(0., .06, size=5)
        noisy.append(y.copy())
        return y

    world, info = learn(observe, seed=seed, budget=budget, parent=parent)
    assert info["reads"] == len(histories) == budget
    assert info["scalars"] == 5*budget
    assert info["actions"] == sum(map(len, histories))
    return world, info, histories, np.stack(noisy)


def evaluate(g, name, anchored, f0, a, b):
    i = int(name == "law")
    parent, base, _, _ = fit(f0, g, i)
    before = parent.keys()
    first = fit(a, g, i, parent)
    assert parent.keys() == before
    second = fit(b, g, i, parent)
    assert parent.keys() == before
    w1, r1, q1, y1 = first
    w2, r2, q2, y2 = second
    same_queries = all(np.array_equal(x, y) for x, y in zip(q1, q2))
    assert same_queries == (r1["queries"] == r2["queries"])
    same_readings = np.array_equal(y1, y2)
    same_fit = w1.export() == w2.export()
    # The evaluator knows the affected channel only after both models are fixed.
    probe = np.empty((0, 2)) if name == "state" else np.array([[1., 0.]])
    sensor_idx, = np.flatnonzero(b(probe) != f0(probe))
    rng = np.random.default_rng([1501002, g, i])
    words = [rng.uniform(-1,1,(128,t,2)) for t in (8,16)]
    pred = [np.concatenate([w.predict(x) for x in words]) for w in (w1, w2)]
    true = [np.stack([f(seq) for batch in words for seq in batch]) for f in (a, b)]
    same_prediction = np.array_equal(*pred)
    assert np.isfinite(pred).all() and np.isfinite(true).all()
    if not anchored:
        assert same_queries and same_readings and same_fit and same_prediction
        assert np.array_equal(*true)
        assert r1["diagnosis"] == r2["diagnosis"]
        assert r1["choice"] == r2["choice"]
    else:
        assert not np.array_equal(*true)
    common = dict(group=g, pair=name, anchor=int(anchored),
                  source_reads=base["reads"], source_actions=base["actions"],
                  source_rank=base["rank"], source_redundancy=base["redundant"],
                  same_queries=int(same_queries), same_readings=int(same_readings),
                  same_fit=int(same_fit), same_prediction=int(same_prediction))
    for k, truth, info in ((0, name, r1), (1, "sensor", r2)):
        diagnosis = info["diagnosis"]
        status = ("correct" if truth == diagnosis else
                  "abstained" if diagnosis == "undecided" else "incorrect")
        delta = np.abs(pred[k]-true[k])
        yield dict(**common, truth=truth, diagnosis=diagnosis, status=status,
                   change=",".join(info["changed"]) or "none", choice=info["choice"],
                   sensor_number=int(sensor_idx),
                   exact_sensor=(int(info["choice"] == "sensor"+str(sensor_idx)
                                     and diagnosis == "sensor") if k == 1 else ""),
                   reads=info["reads"], actions=info["actions"],
                   query_id=info["queries"],
                   forecast_id=sha(np.asarray(pred[k], dtype="<f8").tobytes()),
                   mae8=float(delta[:128].mean()), mae16=float(delta[128:].mean()))


def summarize(rows):
    for anchored in (0, 1):
        for name in ("state", "law", "all"):
            subset = [t for t in rows if t["anchor"] == anchored
                      and (name == "all" or t["pair"] == name)]
            # Count pairs once, using one row per pair.
            pairs = [t for t in subset if t["truth"] != "sensor"]
            probes = [t for t in subset if t["truth"] == "sensor"]
            n = len(subset)
            assert n == 2*len(pairs) == 2*len(probes)
            counts = Counter(t["status"] for t in subset)
            if not anchored:
                assert counts["correct"] <= n//2
            yield dict(anchor=anchored, pair=name, n=n, pairs=len(pairs),
                       correct=counts["correct"], abstained=counts["abstained"],
                       incorrect=counts["incorrect"], abstain_rate=counts["abstained"]/n,
                       correct_rate=counts["correct"]/n, error_rate=counts["incorrect"]/n,
                       **{k:sum(t[k] for t in pairs) for k in
                          ("same_queries","same_readings","same_fit","same_prediction")},
                       exact_sensor=sum(t["exact_sensor"] for t in probes),
                       sensor_total=len(probes),
                       mae8=np.mean([t["mae8"] for t in subset]),
                       mae16=np.mean([t["mae16"] for t in subset]))


def table(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Please run without -O")
    files = ("ambiguity.py", "check_equivalence.py", "cwm15.py", "language15.py")
    hashes = {p: sha((ROOT/p).read_bytes()) for p in files}
    rows = [r for g in range(16) for case in make(g) for r in evaluate(g,*case)]
    assert len(rows) == 128
    summary = list(summarize(rows))
    assert hashes == {p: sha((ROOT/p).read_bytes()) for p in files}
    OUT.mkdir(exist_ok=True)
    table("equivalence.csv",rows)
    table("equivalence_summary.csv",summary)
    (OUT/"equivalence_inputs.json").write_text(
        json.dumps(hashes,indent=2,sort_keys=True)+"\n",encoding="utf8")
    for t in summary:
        print(t)


if __name__ == "__main__":
    main()
