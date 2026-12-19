"""Synthetic checks. Run python -B -m scoring.test_scoring from stage11."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from . import analyze


def synthetic():
    kinds = ("familiar", "familiar", "recombine", "joint", "joint", "joint", "null", "hidden")
    rows = []
    for p in ("active", "shared"):
        for role in ("source", "target"):
            arms = "old cwm scratch kernel houdini".split()
            if p == "shared":
                arms.extend("native raw_h raw_s program".split())
                if role == "target":
                    arms.extend("reuse wrong h_reuse h_wrong onlyreuse onlywrong".split())
            for i, k in enumerate(kinds):
                for g in range(16):
                    for a in arms:
                        # Shared comparison: a large matching group effect cancels.
                        # The single recombine and three joint families count equally.
                        delta = {"old": 4 * (k == "recombine"), "scratch": 1,
                                 "kernel": 2 * (g == 0), "houdini": -1,
                                 "reuse": -2, "h_reuse": -1, "onlywrong": 5}.get(a, 0)
                        if k not in ("recombine", "joint") or p == "active":
                            delta = 1000 * (a == "old")
                        rows.append(dict(group=g, family=f"f{i}", kind=k, policy=p, role=role,
                                         arm=a, mae=10 + 100 * g + delta, hit=g % 2, new=0,
                                         accept=1, seconds=0, control=-1 if g % 2 else 3 / 8,
                                         unused="ignored"))
    return rows


class TestScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic()

    def setUp(self):
        # Keep test output beneath this package even on Windows.
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def test_weights_and_bootstrap(self):
        t = analyze(self.rows, self.out)
        self.assertEqual(t["audit"]["n_rows"], 4352)
        self.assertEqual([x["diff"] for x in t["primary"]], [-1, -1, -0.125, 1, -2, -2, -1, 0])
        self.assertEqual([x["diff"] for x in t["secondary"]], [-5, -1])
        self.assertEqual([x["win"] for x in t["primary"]], [1, 1, 0, 0, 1, 1, 1, 0])
        self.assertTrue(all(r["n_objects"] == 64 for r in t["primary"]))
        # Count at group zero is Binomial(16, 1/16). Its 99.6875th percentile is 4.
        cdf = lambda x: sum(math.comb(16, i) * (1 / 16) ** i * (15 / 16) ** (16 - i)
                            for i in range(x + 1))
        self.assertTrue(cdf(3) < 1 - .025 / 8 < cdf(4))
        self.assertEqual((t["primary"][2]["lo"], t["primary"][2]["hi"]), (-.5, 0.))
        self.assertTrue(all(r["control"] == .375 and r["n_control"] == r["n"] // 2
                            for r in t["families"]))
        self.assertEqual({r["n"] for r in t["overall"]}, {64, 96})
        self.assertEqual({r["kind"] for r in t["kinds"]}, {r["kind"] for r in self.rows})
        self.assertEqual(len(t["families"]), 34 * 8)
        with (self.out / "primary.csv").open(encoding="utf8", newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 8)
        self.assertEqual(json.loads((self.out / "audit.json").read_text(encoding="utf8")),
                         t["audit"])
        self.assertEqual(t, analyze(({k: str(v) for k, v in row.items()}
                                     for row in reversed(self.rows)), self.out))

    def test_no_control_reading(self):
        t = analyze([dict(r, control=-1) for r in self.rows], self.out)
        self.assertTrue(all(r["control"] is None and not r["n_control"] for r in t["overall"]))

    def test_rejections(self):
        for change in ({"group": 16}, {"mae": float("nan")}, {"seconds": -1},
                       {"control": .76}, {"new": 2}, {"kind": "joint"}, {"arm": "x"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze([dict(self.rows[0], **change)] + self.rows[1:], self.out)
        for bad in (self.rows[1:], self.rows + self.rows[:1],
                    [r for r in self.rows if r["arm"] != "onlywrong"]):
            with self.assertRaises(ValueError):
                analyze(bad, self.out)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
