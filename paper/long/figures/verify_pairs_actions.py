"""Recompute the post-review and Stage 23 tables from the supplied CSVs.

Run with Python 3 and NumPy. No model, simulator, or cached bootstrap is used.
Input errors, scores, model provenance and logged choices are treated as observations.
"""
import csv
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "../../research"
REVIEW = ROOT / "stage20_review" / "results"
S23 = ROOT / "stage23" / "results"
POLICIES = ("active", "random", "cover")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, name, n):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == n, f"{name}: expected {n} rows, got {len(rows)}")
    return rows


def check(row, **values):
    for key, value in values.items():
        raw = row[key]
        same = raw == value if isinstance(value, str) else isclose(
            float(raw), value, rel_tol=1e-10, abs_tol=1e-10)
        if not same:
            raise ValueError(f"{list(row.values())[:4]} {key}: CSV {raw!r}, computed {value!r}")


def index(rows, keys, expected):
    tab = {tuple(r[k] for k in keys.split()): r for r in rows}
    require(len(tab) == len(rows) and set(tab) == set(expected), f"invalid {keys} grid")
    return tab


def names(panels, n=8):
    return [p + str(i) for p in panels for i in range(n)]


def numbers(r, keys):
    return [float(r[k]) for k in keys.split()]


def avg(rows, k):
    return mean(float(r[k]) for r in rows)


def total(rows, k):
    return sum(int(r[k]) for r in rows)


def win(x, *refs):
    return int(all(x <= .9 * b and x <= b - .05 for b in refs))


def paired(rows, left, right, panels, width, size, draw, tail, tolerance=1e-9):
    """Reduce to paired stream means before sampling streams within each panel."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["stream"]].append(r)
    require(len(groups) == len(panels)*width and all(len(g) == size for g in groups.values()),
            f"unbalanced streams in {left} vs {right}")
    x, y = (np.array([avg(groups[s], k) for s in names(panels, width)])
            for k in (left, right))
    d = (x - y).reshape(len(panels), width)
    sample = sum(row[draw[:, j]].mean(axis=1) for j, row in enumerate(d)) / len(d)
    lo, hi = np.quantile(sample, [tail, 1 - tail])
    counts = (int((d < -tolerance).sum()), int((abs(d) <= tolerance).sum()),
              int((d > tolerance).sum()))
    return x.mean(), y.mean(), d, lo, hi, counts


def review():
    rows = read(REVIEW, "new_scores", 480)
    conditions = ["three", "replica"]
    index(rows, "stream condition role", product(names("ijk", 16), conditions,
                                                ["ab", "cd", "novel", "partial", "return"]))
    for r in rows:
        role = r["role"]
        mixed = role in ("ab", "cd")
        paired_source = r["method"] in ("bridge", "wire", "raw")
        lookup = {"return": "abcd"[int(r["stream"][1:]) % 4], "novel": "nn", "partial": "cp"}
        src = [lookup.get(s, s) for s in r["origins"].split(",")]
        correct = int(mixed and paired_source and role == src[0][0] + src[1][-1])
        e = float(r["cwm8"])
        strict = correct * win(e, *numbers(r, "single8 stage198 cold8 either8 sysid8 direct8 drop_r8 drop_d8"))
        check(r, panel=r["stream"][0], mix=int(mixed), used=int(paired_source), correct=correct,
              strict=strict, strict_bridge=strict * int(r["method"] == "bridge"))
        if r["method"] != "bridge":
            check(r, rewire8=e)

    plan = [(1, "cwm8", "single8"), (1, "cwm8", "rewire8"), (1, "single8", "stage198"),
            (1, "cwm32", "single32"), (0, "cwm8", "single8")]
    draw = np.random.default_rng(216873).integers(16, size=(50000, 3, 16))
    for t, (m, a, b) in zip(read(REVIEW, "contrasts", 5), plan):
        subset = [r for r in rows if int(r["mix"]) == m]
        x, y, d, lo, hi, (w, t0, l) = paired(subset, a, b, "ijk", 16, 4 if m else 6,
                                           draw, .005, 1e-10)
        i, j, k = d.mean(axis=1)
        passed = int(hi < 0 and max(i, j, k) < 0 if m else hi < .025)
        check(t, mixed=m, method=a, base=b, err=x, ref=y, diff=d.mean(), pct=100*(1-x/y),
              lo=lo, hi=hi, i=i, j=j, k=k, win=w, tie=t0, loss=l, pass_test=passed)
        print(f"review mix={m} {a}-{b}  {d.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] pass={passed}")

    tab = index(read(REVIEW, "by_family", 12), "panel rep",
                product(["all", *"ijk"], ["all", *conditions]))
    for (p, rep), t in tab.items():
        group = [r for r in rows if p in ("all", r["panel"]) and rep in ("all", r["condition"])]
        mix = [r for r in group if int(r["mix"])]
        other = [r for r in group if not int(r["mix"])]
        vals = {k: avg(mix, k) for k in
                "stage198 single8 rewire8 cwm8 single32 cwm32 ideal8 linked8 receiver8 linear8 sysid8 cold8".split()}
        vals.update({k: total(mix, k) for k in ("used", "correct", "strict", "strict_bridge")})
        hits = Counter((r["stream"], r["role"]) for r in mix if int(r["strict"]))
        twice = sum(v == 2 for v in hits.values()) if rep == "all" else ""
        check(t, mixed=len(mix), other=len(other), off=total(other, "used"), strict_twice=twice,
              pair_pct=100*(1-vals["cwm8"]/vals["single8"]),
              bridge_pct=100*(1-vals["cwm8"]/vals["rewire8"]), **vals)
        if p == rep == "all":
            check(t, mixed=192, used=140, correct=130, strict=18, strict_bridge=17, strict_twice=4, off=18)
            extra = Counter((r["stream"], r["role"]) for r in mix if int(r["strict"]) and
                            win(*numbers(r, "cwm8 rewire8")))
            print("review 192 mixed, 140 paired, 130 correct, 18 strict, 17 via bridge, 4 strict twice")
            print(f"strict including rewire margin={sum(extra.values())}, twice={sum(v==2 for v in extra.values())}")


def actions(rows):
    for r in rows:
        e = float(r["main8"])
        src = int(r["src"])
        check(r, panel=r["stream"][0], borrow=int(src >= 0), from_c=int(src == 1))
        if r["role"] == "C":
            limit, a, b, best, seq = numbers(r, "threshold prior expanded best_new best23")
            clean = int(r["fresh"]) * win(e, *numbers(r, "clear8 instant8"))
            def gate(candidate, old):
                return int(candidate <= limit < old and win(candidate, old))
            check(r, eligible=int(a > limit), possible=gate(best, a), confirmed=clean*gate(e, a),
                  exclusive_possible=gate(seq, b),
                  exclusive=clean*gate(e, b)*int(r["who"].startswith("seq_")))
            for p in POLICIES:
                z = [float(r[p+"_zC"]), -float(r[p+"_zD"])]
                check(r, **{p+"_error": mean((v > 0) + .5*(v == 0) for v in z),
                            p+"_correct": mean(int(v < -1.645) for v in z),
                            p+"_wrong": mean(int(v > 1.645) for v in z)})
            continue

        d = float(r["challenger8"])
        good, bad = win(d, e), win(e, d)
        check(r, can_correct=good, can_harm=bad, oracle=min(e, d))
        for p in POLICIES:
            switch = int(float(r[p+"_z"]) > 1.645)
            check(r, **{p+"_switch": switch, p+"_correct": switch*good,
                        p+"_wrong": switch*bad, p+"_final": d if switch else e})
        if r["foreign_source"] == "local":
            check(r, foreign=float(r["cold8"]), foreign_strict=0)
        else:
            controls = numbers(r, "foreign_local cold8 best_fixed foreign_clear foreign_instant")
            check(r, foreign_strict=win(float(r["foreign"]), *controls))
        if r["role"] == "R":
            old = int(src == 1)*win(e, *numbers(r, "blocked8 cold8 best_fixed stage218 clear8 instant8"))
            check(r, original=old, strict=old*win(e, float(r["same8"])))


def main_tests():
    folder = S23 / "main"
    rows = read(folder, "scores", 288)
    streams = names("abcd")
    idx = index(rows, "stream rep role", product(streams, "012", "CRN"))
    actions(rows)
    plan = [("C", "main8", "stage228"), ("R", "main8", "stage228"),
            ("R", "main8", "blocked8"), ("N", "main8", "blocked8"), ("R", "foreign", "cold8"),
            ("RN", "active_final", "random_final"), ("RN", "active_final", "cover_final"),
            ("RN", "active_final", "main8"), ("C", "active_error", "random_error"),
            ("C", "active_error", "cover_error")]
    rng = np.random.default_rng(230103)
    draw = rng.integers(8, size=(30000, 4, 8))
    shared = rng.integers(8, size=(30000, 8))
    for j, (t, (roles, a, b)) in enumerate(zip(read(folder, "tests", 10), plan), 1):
        subset = [r for r in rows if r["role"] in roles]
        x, y, d, lo, hi, (w, t0, l) = paired(subset, a, b, "abcd", 8, 3*len(roles), draw, .0025)
        blo, bhi = np.quantile(d.mean(axis=0)[shared].mean(axis=1), [.0025, .9975])
        passed = int(hi < (.025 if j == 4 else 0.))
        check(t, test=j, roles=roles, left=a, control=b, mean=x, ref=y, delta=d.mean(),
              lo=lo, hi=hi, block_lo=blo, block_hi=bhi, wins=w, ties=t0, losses=l, passed=passed)
        print(f"main {j:2d} {roles} {a}-{b}  {d.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] pass={passed}")

    details = index(read(folder, "streams", 96), "stream rep", product(streams, "012"))
    events = {}
    for (s, rep), t in details.items():
        c, r, n = [idx[s, rep, role] for role in "CRN"]
        v = {k: int(c[k]) for k in "eligible possible confirmed exclusive_possible exclusive".split()}
        v.update({k: int(r[k]) for k in ("from_c", "original", "strict", "foreign_strict")})
        v.update(registered=int(c["created"]), joint=v["confirmed"]*v["strict"],
                 old_joint=v["confirmed"]*v["original"], exclusive_joint=v["exclusive"]*v["strict"],
                 wrong=int(r["borrow"])-v["from_c"], n_use=int(n["borrow"]),
                 foreign_use=int(r["foreign_source"] != "local"))
        check(t, panel=s[0], shape=c["shape"], **v)
        events[s, rep] = v
    panels = ["abcd", *"abcd"]
    counts = index(read(folder, "counts", 20), "panel rep", product(panels, [*"012", "all"]))
    for (panel, rep), t in counts.items():
        ids = names(panel)
        rounds = "012" if rep == "all" else rep
        hits = {k: [s for s in ids if all(events[s, j][k] for j in rounds)]
                for k in next(iter(events.values()))}
        same = sum(len({idx[s, j, "C"]["shape"] for j in rounds}) == 1 for s in hits["joint"])
        check(t, n=len(ids), same_shape=same, ids=",".join(hits["joint"]),
              **{k: len(group) for k, group in hits.items()})
    sums = Counter()
    for v in events.values():
        sums.update(v)
    require([sums[k] for k in ("eligible", "possible", "confirmed", "strict", "joint")] ==
            [22, 0, 0, 7, 0], "main event counts")
    print("main 96 runs, 22 eligible, 0 possible, 7 strict reuses, 0 joint")
    probes = index(read(folder, "probes", 15), "panel method", product(panels, POLICIES))
    for (panel, p), t in probes.items():
        c = [r for r in rows if r["panel"] in panel and r["role"] == "C"]
        rn = [r for r in rows if r["panel"] in panel and r["role"] in "RN"]
        vals = {"dual_"+k: avg(c, p+"_"+k) for k in ("error", "correct", "wrong")}
        vals.update({k: total(rn, p+"_"+k) for k in ("switch", "correct", "wrong")})
        check(t, duels=2*len(c), open_n=len(rn), can_correct=total(rn, "can_correct"),
              can_harm=total(rn, "can_harm"), oracle=avg(rn, "oracle"), main8=avg(rn, "main8"),
              final=avg(rn, p+"_final"), **vals)
        if panel == "abcd":
            print(f"{p} switches={vals['switch']} good={vals['correct']} bad={vals['wrong']}")


def followup():
    folder = S23 / "followup"
    identity, targets = read(folder, "identity", 96), read(folder, "open", 192)
    index(identity, "stream rep", product(names("abcd"), "345"))
    index(targets, "stream rep role", product(names("abcd"), "345", "RN"))
    for r in targets:
        a, b = numbers(r, "main alt")
        check(r, can_correct=win(b, a), can_harm=win(a, b))
        for p in (*POLICIES, "contrast"):
            sw = int(r[p+"_switch"])
            require(sw in (0, 1), "invalid switch")
            check(r, **{p: b if sw else a, p+"_correct": sw*win(b, a), p+"_wrong": sw*win(a, b)})
    plan = [*product(["replay", "shift", "open"], ["random", "cover"]), ("open", "main")]
    tabs = index(read(folder, "tests", 7), "task control", plan)
    draw = np.random.default_rng(230201).integers(8, size=(30000, 4, 8))
    for task, control in plan:
        r, prefix, n = (targets, "", 6) if task == "open" else (identity, task+"_", 3)
        x, y, d, lo, hi, _ = paired(r, prefix+"active", prefix+control, "abcd", 8, n, draw, .025/7)
        check(tabs[task, control], active=x, ref=y, delta=d.mean(), lo=lo, hi=hi, passed=int(hi < 0))
        print(f"followup {task} active-{control}  {d.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] pass={int(hi<0)}")


def cases():
    rows = read(S23, "case_rows", 192)
    index(rows, "stream round", [(s, str(j)) for s in names("ijklmn")
                                  for j in range(1, 7 if s[0] in "mn" else 4)])
    for r in rows:
        check(r, panel=r["stream"][0], C_confirmed=int(r["C_gate"] == "confirmed"))
        for p in ("base_", "active_"):
            if r[p+"strict"]:
                strict = int(r[p+"selectedC"]) * int(r[p+"forced_strict"] or 0)
                check(r, **{p+"strict": strict, p+"joint": strict*int(r["C_confirmed"])})
        if r["panel"] == "m":
            better = win(*numbers(r, "base_C_pair base_local_pair"))
            check(r, pass_same_arch=better, joint_same_arch=better*int(r["base_joint"]))
    groups = {p+"_first3": [r for r in rows if r["panel"] == p and int(r["round"]) <= 3]
              for p in "ijklmn"}
    groups.update({s+"_all6": [r for r in rows if r["stream"].startswith(s)]
                   for s in ("m", "m2", "n")})
    tab = index(read(S23, "case_summary", 9), "group", [(k,) for k in groups])
    for name, g in groups.items():
        vals = {"n": len(g)}
        for k in g[0]:
            if k in ("stream", "panel", "shape", "operator", "round") or any(not r[k] for r in g):
                continue
            if k.endswith("_gate"):
                counts = Counter(r[k] for r in g)
                vals.update({k+"_"+label.replace(" ", "_"): n for label, n in counts.items()})
            else:
                vals[k] = avg(g, k)
        check(tab[name,], **vals)
    m2 = groups["m2_all6"]
    hits = [round(64*sum(float(r["mirror_reject_"+k]) for r in m2)) for k in ("gap", "uniform", "cover")]
    shapes = len({r["shape"] for r in m2})
    require([total(m2, "base_joint"), total(m2, "joint_same_arch"), shapes] == [6, 1, 4], "m2 counts")
    print(f"m2 joint=6/6, same-architecture joint=1/6, shapes={shapes}, mirror gap/uniform/cover={hits} of 384")


def extension():
    folder = S23 / "extension"
    rows = read(folder, "scores", 216)
    idx = index(rows, "stream rep role", product(names("def"), "678", "CRN"))
    for (s, rep, role), r in idx.items():
        e = float(r["main8"])
        saved, reused = int(r["winner"] == "local"), int(r["winner"] == "use1")
        check(r, panel=s[0], saved=saved, reused=reused)
        if role == "C":
            old, limit, local = numbers(r, "prior threshold local8")
            ok = saved*int(r["fresh"])*int(e <= limit < old)
            check(r, eligible=int(old > limit), possible=int(local <= limit < old)*win(local, old),
                  confirmed=ok*win(e, old, *numbers(r, "clear8 instant8")))
        if role == "R":
            strict = reused*win(e, *numbers(r, "shadow8 blocked8 cold8 fixed local8 stage218 clear8 instant8"))
            used = int(r["source"] in ("d", "e", "f"))
            check(r, strict=strict, joint=strict*int(idx[s, rep, "C"]["confirmed"]), foreign_used=used,
                  potential=win(*numbers(r, "best_foreign local_only local8 fixed")))
            if not used:
                check(r, foreign=float(r["local_only"]), foreign_strict=0)
            elif not win(*numbers(r, "foreign local_only local8 fixed")):
                check(r, foreign_strict=0)
    tab = index(read(folder, "summary", 9), "panel role", product("def", "CRN"))
    for (p, role), t in tab.items():
        g = [r for r in rows if r["role"] == role and r["panel"] == p]
        measures = "main8 main32 shadow8 shadow32 local8 cold8 blocked8 local_only foreign best_foreign threshold prior"
        flags = "saved reused eligible possible confirmed strict joint foreign_used foreign_strict potential"
        vals = {k: avg(g, k) for k in measures.split() if g[0][k]}
        vals.update({k: total(g, k) for k in flags.split() if g[0][k]})
        if role == "R":
            triple = [s for s in names(p) if all(int(idx[s, j, "R"]["joint"]) for j in "678")]
            vals["triple"] = ",".join(triple)
        check(t, n=len(g), **vals)
    for p in "def":
        c, r = tab[p, "C"], tab[p, "R"]
        check(c, confirmed=17 if p == "d" else 0)
        check(r, strict=8 if p == "d" else 0, joint=6 if p == "d" else 0, triple="", foreign_strict=0)
        print(f"balance {p} confirmed={c['confirmed']} strict={r['strict']} joint={r['joint']} triple=0")


if __name__ == "__main__":
    review()
    main_tests()
    followup()
    cases()
    extension()
    print("Verified 5 review, 10 main and 7 supplementary comparisons plus counts.")
