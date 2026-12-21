"""Recompute discovery, transfer, overlap and paired intervals for Studies 21 and 22.

Run with Python 3 and NumPy. Reads only the bundled CSVs, writes nothing.
The inputs are per-visit errors, precision lines, menu minima and logged decisions.
These tables cannot independently establish training order, operator semantics,
the set of rejected structures or the losses of omitted individual candidates.
"""
import csv
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "../../research"
S21 = ROOT / "stage21" / "results"
S22 = ROOT / "stage21b" / "results"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, *keys):
    out = {tuple(r[k] for k in keys): r for r in rows}
    assert len(out) == len(rows), ("duplicate keys", keys)
    return out


def check(row, **expected):
    for key, value in expected.items():
        actual = row[key]
        ok = actual == value if isinstance(value, str) else abs(float(actual) - value) < 1e-10
        assert ok, (row.get("stream"), row.get("role"), key, actual, value)


def wins(value, *refs):
    v = float(value)
    return all(v <= .9 * float(b) and float(b) - v >= .05 for b in refs)


def sufficient(v, threshold, prior):
    return float(v) <= float(threshold) < float(prior) and wins(v, prior)


def ids(codes):
    return [f"{c}{i}" for c in codes for i in range(8)]


def visits(rows, codes, roles, reps=3, rep="rep"):
    table = index(rows, "stream", rep, "role")
    assert set(table) == set(product(ids(codes), map(str, range(reps)), roles))
    for (sid, _, _), r in table.items():
        assert r.get("panel", sid[0]) == sid[0]
    return table


def intervals(path, data, codes, tests, seed, first=False):
    """Resample whole paired streams within fixed families, after averaging repeats."""
    rows = read(path)
    key = "ref" if first else "control"
    assert [(r["role"], r.get("h", "8"), r[key]) for r in rows] == tests
    rng = np.random.default_rng(seed)
    samples = rng.integers(8, size=(30000, len(codes), 8))
    alpha = .025 / len(tests)
    reps = "01" if first else "012"
    passed = []
    for r, (role, horizon, control) in zip(rows, tests):
        def paired(label):
            return np.array([[mean(float(data[f"{c}{i}", j, role][label + horizon])
                                   for j in reps) for i in range(8)] for c in codes])
        a = paired("chosen" if first else "main")
        b = paired(control)
        d = a - b
        draws = np.stack([d[i, samples[:, i]] for i in range(len(codes))], axis=1)
        lo, hi = np.quantile(draws.mean(axis=(1, 2)), [alpha, 1 - alpha])
        ok = hi < (.025 if role == "N" else 0.)
        pct = 100 * (1 - a.mean() / b.mean())
        if first:
            check(r, model=a.mean(), base=b.mean(), delta=d.mean(), decrease_pct=pct)
        else:
            check(r, chosen=a.mean(), reference=b.mean(), difference=d.mean(), gain=pct)
        check(r, lo=lo, hi=hi, wins=(d < -1e-9).sum(), ties=(abs(d) <= 1e-9).sum(),
              losses=(d > 1e-9).sum(), passed=ok)
        if ok:
            passed.append(f"{role}{horizon}/{control}")
    print(f"  {codes}: {len(rows)} paired intervals verified, passed", ", ".join(passed) or "none")


def summarize(folder, codes, events, version):
    """Check every stream and all per-family intersections, including shape matches."""
    suffix = "_" + codes if version == "refit" else ""
    rep = "repeat" if version == "21" else "rep"
    stream_rows = index(read(folder / f"streams{suffix}.csv"), "stream", rep)
    assert set(stream_rows) == set(events)
    for key, record in events.items():
        check(stream_rows[key], panel=key[0][0], **record)
    if version == "21":
        scopes = {"first": "0", "second": "1", "both": "01"}
    elif version == "bank":
        scopes = {"1": "0", "2": "1", "3": "2", "first_two": "01", "all": "012"}
    else:
        scopes = {"0": "0", "1": "1", "2": "2", "all": "012"}
    counts = index(read(folder / f"counts{suffix}.csv"), "panel",
                   "rep" if version == "refit" else "scope")
    assert set(counts) == set(product([codes, *codes], scopes))
    for (panel, label), row in counts.items():
        group = ids(panel)
        def shared(field):
            return [s for s in group if all(events[s, j][field] for j in scopes[label])]
        values = {k: len(shared(k)) for k in next(iter(events.values())) if k != "shape"}
        check(row, n=len(group), **values)
        if version != "21":
            basis = "confirmed" if version == "bank" else "joint"
            same = sum(len({events[s, j]["shape"] for j in scopes[label]}) == 1 for s in shared(basis))
            if version == "bank":
                check(row, same_shape=same, joint_ids=",".join(shared("joint")))
            else:
                check(row, joint_same_shape=same, ids=",".join(shared("joint")))
        if panel == codes:
            strict = "strict_reuse" if version == "21" else "strict"
            print(f"  {panel} {label}: discovery {values['confirmed']}, strict reuse {values[strict]},"
                  f" joint {values['joint']}/{len(group)}", ",".join(shared("joint")))


def study21():
    print("Study 21")
    tests = [("C", "8", x) for x in ("stage19", "sysid", "nocreate", "random", "coverage")]
    tests += [("C", "32", "stage19"), ("R", "8", "noreuse"), ("N", "8", "noreuse")]
    main = visits(read(S21 / "main/scores.csv"), "efgh", "ACDRN", 2, "repeat")
    intervals(S21 / "main/contrasts.csv", main, "efgh", tests, 219103, True)
    familiar = visits(read(S21 / "familiar.csv"), "abcd", "ACDRN", 2, "repeat")
    overlaps = index(read(S21 / "intersections.csv"), "suite", "group", "scope")
    for codes, data, cohort in [("efgh", main, "primary"), ("abcd", familiar, "familiar")]:
        events, reduced = {}, {}
        for sid, j in product(ids(codes), "01"):
            c, r, n = (data[sid, j, role] for role in "CRN")
            for role in "ACDRN":
                z = data[sid, j, role]
                check(z, n=12 if role in "ACD" else 3, create=z["action"] == "create",
                      reuse=z["action"] == "reuse", reuse_c=z["action"] == "reuse" and z["src"] == "1")
                if data is main:
                    check(z, matched8=float(z["chosen8"]))
            p, t, e = map(float, (c["prior"], c["threshold"], c["chosen8"]))
            assert p <= float(c["best19"]) + 1e-10
            numeric = c["action"] == "create" and sufficient(e, t, p)
            discovered = numeric and c["fresh"] == c["stateful"] == "1"
            confirmed = discovered and wins(e, c["clear8"], c["instant8"], c["sysid8"])
            possible = sufficient(c["best_new"], t, p)
            active = c["targeted"] == "1" and wins(e, c["random8"], c["coverage8"])
            a = dict(eligible=p > t, possible=possible, numeric=numeric, discovery=discovered,
                     confirmed=confirmed, targeted=int(c["targeted"]), active_win=active)
            check(c, **a)
            used = r["reuse_c"] == "1"
            if used:
                assert c["action"] == "create" and c["operator"] == r["operator"] != ""
            strict = used and wins(r["chosen8"], r["clear8"], r["cold8"], r["noreuse8"])
            check(r, transfer=strict)
            joint = confirmed and strict
            events[sid, j] = dict(**a, reuse_c=used, strict_reuse=strict, joint=joint,
                                  wrong_source=int(r["reuse"]) - used, off_target=int(n["reuse"]),
                                  from_c_on_n=int(n["reuse_c"]))
            reduced[sid, j] = dict(possible=possible, confirmed=confirmed, use=used, transfer=strict,
                                   strict_sysid=confirmed and float(c["sysid8"]) > t,
                                   false_use=int(n["reuse"]), joint=joint, with_action=joint and active)
        if data is main:
            summarize(S21 / "main", codes, events, "21")
        for group, scope in product(["all", *codes], ["0", "1", "twice"]):
            subset = ids(codes if group == "all" else group)
            common = {k: [s for s in subset if all(reduced[s, j][k] for j in
                      ("01" if scope == "twice" else scope))] for k in next(iter(reduced.values()))}
            check(overlaps[cohort, group, scope], joint_ids=",".join(common["joint"]),
                  **{k: len(v) for k, v in common.items()})
    history = index(read(S21 / "history.csv"), "stream")
    privileged = index(read(S21 / "privileged.csv"), "stream")
    assert set(history) == set(privileged) == set(product(ids("abcd")))
    for key, row in history.items():
        e, t, p = row["chosen8"], row["test_threshold"], row["old_best"]
        ok = row["action"] == "create" and sufficient(e, t, p)
        check(row, possible=sufficient(row["new_best"], t, p), numeric=ok,
              verified=ok and wins(e, row["clear8"], row["instant8"], row["sysid8"]))
        assert sufficient(privileged[key]["privileged8"], t, p)
    print("  Development replay: menus, verified, privileged",
          sum(int(r["old_count"]) for r in history.values()),
          sum(int(r["verified"]) for r in history.values()), len(privileged))
    controls21(main)


def controls21(main):
    stress = visits(read(S21 / "stress.csv"), "efgh", "CR", 2, "repeat")
    filters = index(read(S21 / "filters.csv"), "stream", "repeat")
    diagnostics = index([r for r in read(S21 / "diagnostics.csv") if r["cohort"] == "runs"],
                        "stream", "repeat", "role", "tests")
    found = set()
    for (sid, j, role), z in stress.items():
        x = main[sid, j, role]
        check(z, choice=x["name"])
        if role == "R":
            check(z, strict_reuse=x["reuse_c"] == "1" and wins(z["chosen"], z["clear"], z["cold"], z["noreuse"]))
            continue
        ok = (x["fresh"] == x["stateful"] == "1" and sufficient(z["chosen"], z["threshold"], z["prior"])
              and wins(z["chosen"], z["clear"], z["instant"], z["sysid"]))
        check(z, confirmed=ok)
        check(filters[sid, j], chosen=float(z["chosen"]), confirmed=ok,
              fixed=float(diagnostics[sid, j, "C", "4096"]["diagnostic"]))
        if ok:
            found.add((sid, j))
            assert float(z["simple"]) < float(z["chosen"])
    assert found == {(s, j) for (s, j, role), x in main.items() if role == "C" and x["confirmed"] == "1"}
    for size in ("512", "4096"):
        reached, margins, forced = 0, 0, 0
        for sid, j in product(ids("efgh"), "01"):
            for role in "CR":
                original = main[sid, j, role]
                z = original if size == "512" else stress[sid, j, role]
                if role == "R" and main[sid, j, "C"]["action"] != "create":
                    assert (sid, j, role, size) not in diagnostics
                    continue
                row = diagnostics[sid, j, role, size]
                error = float(row["diagnostic"])
                check(row, selected=float(z["chosen8" if size == "512" else "chosen"]))
                if z["threshold"]:
                    check(row, L=float(z["threshold"]))
                if role == "C":
                    ok = sufficient(error, row["L"], z["prior"])
                    check(row, fixed_numeric=ok, against_prior=float(z["prior"]),
                          wins_fixed=wins(row["selected"], error))
                    if sid.startswith("f"):
                        reached += error <= float(row["L"])
                        margins += ok
                else:
                    ok = wins(error, row["erase"], row["noreuse"], row["cold"])
                    check(row, beats_all=ok, used=int(original["reuse_c"]))
                    forced += ok
        print(f"  {size} probes: thermal fixed filter reached line {reached}/16,"
              f" cleared margins {margins}/16, forced transfers {forced}")
    repeats = index(read(S21 / "repeat.csv"), "stream", "repeat", "role", "extra", "batch")
    assert len(repeats) == 8192
    for extra in ("3", "12"):
        counts = dict.fromkeys(sorted(found), 0)
        for sid, j, role, batch in product(ids("efgh"), "01", "RN", map(str, range(32))):
            z = repeats[sid, j, role, extra, batch]
            strict = role == "R" and z["from_c"] == "1" and wins(z["chosen"], z["cold"], z["noreuse"], z["cleared"])
            joint = strict and (sid, j) in found
            check(z, strict=strict, joint=joint)
            if joint:
                counts[sid, j] += 1
                assert not wins(z["chosen"], z["fixed"])
        print(f"  {extra} extra validation paths, conditional joint successes out of 32 batches:", counts)


def bank22(folder, codes):
    tests = [("C", "8", k) for k in ("nocreate", "nobank", "stage21", "full_fixed")]
    tests += [("R", "8", k) for k in ("no_main", "independent", "random", "coverage", "stage21")]
    tests += [("N", "8", "independent")]
    table = visits(read(folder / "scores.csv"), codes, "ACDRN")
    intervals(folder / "contrasts.csv", table, codes, tests, 211503)
    events = {}
    for sid, j in product(ids(codes), "012"):
        c, r, n = (table[sid, j, role] for role in "CRN")
        for role in "ACDRN":
            z = table[sid, j, role]
            check(z, fit=9 if role in "ACD" else 3, saved=z["kind"] == "use",
                  from_c=z["kind"] == "use" and z["src"] == "1")
            assert float(z["best_fixed"]) <= min(float(z[f"full_{k}8"]) for k in ("static", "fixed", "multi", "wide"))
            if z["from_c"] == "1":
                assert c["op"] == z["op"] != "" and c["kind"] in ("create", "bank")
        p, expanded, t, e = map(float, (c["prior"], c["expanded"], c["threshold"], c["main8"]))
        assert expanded <= p <= min(float(c[k]) for k in ("oldbest", "best_fixed", "sysfull8"))
        created = c["kind"] in ("create", "bank")
        numeric = created and sufficient(e, t, p)
        state = c["new"] == c["temporal"] == "1" and wins(e, c["clear8"], c["instant8"])
        discovery = dict(eligible=p > t, possible=sufficient(c["bestnew"], t, p), numeric=numeric,
                         confirmed=numeric and state, exclusive_possible=sufficient(c["bestbank"], t, expanded),
                         exclusive=c["kind"] == "bank" and state and sufficient(e, t, expanded))
        check(c, **discovery)
        e, fixed = r["main8"], r["best_fixed"]
        used = r["from_c"] == "1"
        base = used and wins(e, r["no_main8"], r["cold8"], r["clear8"])
        strict = base and wins(e, fixed)
        check(r, available=created)
        assert created == bool(r["force_c8"])
        transfer = dict(available=created, from_c=used, old_strict=base, strict=strict,
                        end_to_end=strict and wins(e, r["independent8"]),
                        forced=created and wins(r["force_c8"], fixed, r["no_main8"], r["cold8"], r["force_clear8"]),
                        action_gain=wins(e, r["random8"], r["coverage8"]))
        check(r, **transfer)
        events[sid, j] = dict(**discovery, **transfer, shape=c["shape"],
                              discovers_without_fixed=int(c["discovers_without_fixed"]),
                              random_c=int(r["random_c"]), coverage_c=int(r["coverage_c"]),
                              joint=discovery["confirmed"] and strict, pure=discovery["exclusive"] and strict,
                              strict_active=discovery["confirmed"] and transfer["end_to_end"] and transfer["action_gain"],
                              wrong=int(r["saved"]) - used, unrelated=int(n["saved"]), c_on_n=int(n["from_c"]))
    summarize(folder, codes, events, "bank")


def refit_source(c, suffix):
    p, t = float(c["prior"]), float(c["threshold"])
    assert p <= min(float(c["best_fixed" if suffix else "fixed_best"]), float(c["stage21" + suffix])) + 1e-10
    e = c["main" + suffix]
    ok = c["novel"] == "1" and sufficient(e, t, p) and wins(e, c["clear" + suffix], c["instant" + suffix])
    check(c, confirmed=ok)
    return ok


def refit_transfer(r, suffix):
    check(r, reuse=int(r["source"]) >= 0, from_c=r["source"] == "1")
    refs = [r[k + suffix] for k in ("cold", "noreuse", "stage21", "clear", "instant")]
    ok = r["role"] == "R" and r["source"] == "1" and wins(
        r["main" + suffix], r["best_fixed" if suffix else "fixed_best"], *refs)
    if r["strict"]:
        check(r, strict=ok)
    return ok


def refit22():
    folder = S22 / "full"
    tests = [("C", "8", k) for k in ("stage21", "nopair")]
    tests += [("R", "8", k) for k in ("stage21", "noreuse", "random", "coverage")]
    tests += [("N", "8", "noreuse")]
    data = visits(read(folder / "scores.csv"), "ijklmn", "CRN")
    for codes in ("ijkl", "mn"):
        intervals(folder / f"contrasts_{codes}.csv", data, codes, tests, 211603)
        events = {}
        for sid, j in product(ids(codes), "012"):
            c, r, n = (data[sid, j, role] for role in "CRN")
            confirmed = refit_source(c, "8")
            strict = refit_transfer(r, "8")
            active = wins(r["main8"], r["random8"], r["coverage8"])
            check(r, active=active)
            for z in (r, n):
                check(z, reuse=int(z["source"]) >= 0, from_c=z["source"] == "1")
                if z["source"] == "1":
                    assert c["created"] == "1" and c["op"] == z["op"] != ""
            eligible = float(c["prior"]) > float(c["threshold"])
            possible = sufficient(c["bestnew"], c["threshold"], c["prior"])
            check(c, eligible=eligible, possible=possible)
            events[sid, j] = dict(shape=c["shape"], eligible=eligible, possible=possible,
                                  confirmed=confirmed, available=int(c["created"]), from_c=int(r["from_c"]),
                                  strict=strict, joint=confirmed and strict, active=active,
                                  joint_active=confirmed and strict and active,
                                  wrong=int(r["reuse"]) - int(r["from_c"]), off=int(n["reuse"]))
        summarize(folder, codes, events, "refit")
    short = read(S22 / "short.csv")
    assert len(short) == 192
    original = visits([r for r in short if r["probes"] == "512"], "mn", "RN")
    extra = visits([r for r in short if r["probes"] == "4096"], "mn", "RN")
    fresh = visits(read(S22 / "replication.csv"), "mn", "CRN")
    for k, row in extra.items():
        check(row, **{field: original[k][field] for field in ("source", "winner", "from_c", "reuse")})
    for label, targets in (("512", original), ("4096", extra), ("replication", fresh)):
        successes = {sid: set() for sid in ids("mn")}
        for sid, j in product(ids("mn"), "012"):
            # Changing R/N test paths leaves the C score of the full study intact.
            source = (fresh if targets is fresh else data)[sid, j, "C"]
            discovered = refit_source(source, "" if targets is fresh else "8")
            for role in "RN":
                z = targets[sid, j, role]
                joint = refit_transfer(z, "") and discovered
                if role == "R" or targets is not fresh:
                    check(z, joint=joint)
                if joint:
                    successes[sid].add(j)
                    if targets is fresh:
                        assert source["shape"] == z["shape"] != ""
        print(f"  Three paths ({label}): joint successes by stream",
              {s: len(v) for s, v in successes.items() if v}, "of 3 each, 16 streams")
        if targets is original or targets is fresh:
            assert len(successes["m2"]) == 3
    m2 = {d["m2", j, "C"]["shape"] for d in (data, fresh) for j in "012"}
    assert len(m2) == 4
    print("  m2: 6/6 joint successes, four distinct source topologies")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable evidence checks.")
    study21()
    print("Study 22, first study and positive controls")
    bank22(S22 / "prospective", "ijkl")
    bank22(S22 / "positive", "pq")
    print("Study 22, full-data refit (development ijkl and new mn separately)")
    refit22()
    print("PASS: 42 intervals including controls and development, visit gates and overlaps.")
