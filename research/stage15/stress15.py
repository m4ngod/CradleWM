"""Exploratory shortcut check. Read only locked models and existing study outputs."""
import csv
import json

import exam_a
import extended15 as ext
from follow15 import fresh, collect, locks
from run15 import P, Meter, write, assess, target_func, label, SINGLES, np


def short_reset(cb, seed, n):
    # Same first four queries and noise, no access to the scoring sequences.
    meter = Meter(cb, seed+[0], n)
    return np.mean([meter(np.empty((0, 2))) for _ in range(4)], 0)


def shortcut(start, end):
    changed = np.flatnonzero(np.abs(end-start) > .2)
    if len(changed) == 1:
        return "sensor", int(changed[0])
    return ("law" if len(changed) == 0 else "state"), -1


def original(k):
    with (P/"results"/k/"scores.csv").open(encoding="utf8") as f:
        return {(int(r["group"]), int(r["slot"]), r["truth"]): r for r in csv.DictReader(f)}


def stress():
    locks("c")
    with (P/"results/c/programs.jsonl").open(encoding="utf8") as f:
        sources = {tuple(d["index"][:2]): d["record"] for d in map(json.loads, f)
                   if d["index"][-1] == "source"}
    assert len(sources) == 64
    rows = []
    for k in ("a", "c"):
        reference = original(k)
        for g in range(16):
            tasks = exam_a.make(g) if k == "a" else fresh(exam_a, g+16)
            for j, (name, sim) in enumerate(tasks):
                root = [150011 if k == "a" else 150033, g, j]
                start = short_reset(sim, root+[0], 192)
                probe = np.random.default_rng(root+[7]).uniform(-1,1,(20,8,2))
                for flags in SINGLES + ([None] if k == "c" else []):
                    if flags is None:
                        # Re-zero a replacement at the unchanged initial state.
                        # Keep its new direction, with all other channels unchanged.
                        empty = np.empty((1,0,2))
                        shift = sim(empty) - sim(empty, sensor=True)
                        def cb(u):
                            return sim(u, sensor=True) + shift
                        assert np.allclose(cb(empty), sim(empty), rtol=0, atol=1e-13)
                        truth = "sensor"
                        record = sources[g,j]
                        source = ext.restore(record["export"])
                        assert source.keys() == record["after"]
                        data, _ = collect(cb, root+[1], 48, source)
                        w, info = ext.adapt(data, source)
                        cold = ext.adapt(data)[0]
                        score = assess(cb, root+[1], dict(model=w, cold=cold, frozen=source))
                        cause, choice = info["diagnosis"], info["choice"]
                        assert source.keys() == record["after"]
                    else:
                        truth = label(flags)
                        cb = target_func(sim, flags)
                        row = reference[g,j,truth]
                        assert row["device"] == name
                        cause, choice = row["cause"], row.get("chosen", row.get("deployed"))
                        score = {m+str(h):float(row[m+str(h)]) for h in (8,32)
                                 for m in ("model","cold","frozen")}
                    end = short_reset(cb, root+[1], 48)
                    if flags is None:
                        assert np.array_equal(end, data.reset.mean(0))
                    rule, selected = shortcut(start, end)
                    col = -1
                    if truth == "sensor":
                        diff = np.abs(cb(probe) - sim(probe)).max(0)
                        assert (diff > 1e-7).sum() == 1
                        col = int(diff.argmax())
                    right = cause == truth and (col < 0 or choice == "sensor"+str(col))
                    strict = (truth != "keep" and right and
                              score["model8"] <= min(score["frozen8"]*.9, score["frozen8"]-.05))
                    if flags is not None:
                        assert (int(row["right"]), int(row["strict"])) == (right, strict)
                    rows.append(dict(test=k if flags is not None else "zeroed", group=g,
                                     slot=j, device=name, truth=truth, channel=col, rule=rule,
                                     rule_channel=selected, rule_right=int(rule==truth and selected==col),
                                     cause=cause, choice=choice, right=int(right), strict=int(strict),
                                     **score))
    assert len(rows) == 576
    summaries = []
    for test in ("a", "c", "zeroed"):
        for case in ("changes", "keep", "law", "state", "sensor"):
            group = [r for r in rows if r["test"]==test and
                     (r["truth"]!="keep" if case=="changes" else r["truth"]==case)]
            if not group or (test=="zeroed" and case=="changes"):
                continue
            nums = {field:sum(r[field] for r in group) for field in ("rule_right","right","strict")}
            avg = {key:np.mean([r[key] for r in group]) for key in score}
            summaries.append(dict(test=test, case=case, n=len(group), **nums, **avg))
            print(test, case, len(group), *nums.values(), *(round(a,5) for a in avg.values()))
    write(P/"extra/stress.csv", rows)
    write(P/"extra/stress_summary.csv", summaries)


if __name__ == "__main__":
    stress()
