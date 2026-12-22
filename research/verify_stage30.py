"""Check the public Stage 30 study and preprint from a repository checkout."""
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research" / "stage30"
PAPER = ROOT / "paper" / "stage30"
REVIEW = PAPER / "review" / "CradleWM-Stage30-Anonymous"
DATA = STUDY / "expected" / "main"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name):
    with (DATA / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate():
    if not __debug__:
        raise ValueError("Keep Python assertions enabled")
    assert digest(ROOT / "CradleWM-1.0-Preprint.pdf") == digest(PAPER / "CradleWM-Stage30.pdf")
    for name in ("protocol.lock", "worlds.lock", "checks.lock"):
        for path, expected in json.loads((STUDY / name).read_text("utf8")).items():
            assert digest(STUDY / path) == expected, path
    with zipfile.ZipFile(str(REVIEW) + "-Supplement.zip") as archive:
        assert archive.testzip() is None
        entries = set(archive.namelist())
        listed = {"SHA256SUMS"}
        for line in (STUDY / "SHA256SUMS").read_text("utf8").splitlines():
            expected, path = line.split("  ", 1)
            assert digest(STUDY / path) == expected, path
            listed.add(path)
        assert entries == listed
        for path in listed:
            assert (STUDY / path).read_bytes() == archive.read(path), path
        prior = archive.read("previous-study.zip")
    for _ in range(2):
        with zipfile.ZipFile(io.BytesIO(prior)) as history:
            assert history.testzip() is None
            assert "README.md" in history.namelist()
            if "previous-study.zip" in history.namelist():
                prior = history.read("previous-study.zip")
    with zipfile.ZipFile(PAPER / "CradleWM-Stage30-LaTeX.zip") as signed, \
            zipfile.ZipFile(str(REVIEW) + "-Source.zip") as review:
        assert signed.testzip() is None and review.testzip() is None
        assert set(signed.namelist()) == {"source/" + name for name in review.namelist()}
        for name in review.namelist():
            data = signed.read("source/" + name)
            assert (PAPER / "source" / name).read_bytes() == data, name
            if name not in ("article.tex", "README.md"):
                assert review.read(name) == data, name
    summary = [r for r in rows("summary.csv") if r["mode"] == "dynamic"]
    assert len(summary) == 18 and all(int(r["n_pairs"]) == 432 for r in summary)
    err = {r["arm"]: float(r["R"]) for r in summary}
    assert len({err[p + "_freeze"] for p in ("active", "random", "full")}) == 1
    primary = rows("primary.csv")
    assert len(primary) == 5
    for r in primary:
        if r["metric"] == "R":
            gain = err[r["control"]] - err[r["arm"]]
        else:
            assert r["metric"] == "R_gain"
            def reduction(policy):
                return err[policy + "_freeze"] - err[policy + "_edit"]
            gain = reduction(r["arm"]) - reduction(r["control"])
        assert math.isclose(gain, float(r["effect"]), abs_tol=1e-12)
        assert .001 < float(r["lo"]) < gain < float(r["hi"])
        assert sum(int(r["setting_" + k]) for k in ("wins", "losses", "ties")) == 72
    for control, published in (("random_edit", 3.81), ("full_edit", 3.49), ("active_freeze", 6.70)):
        assert round(100 * (1 - err["active_edit"] / err[control]), 2) == published
    line = {r["policy"]: r for r in rows("lineage.csv") if r["design"] == "-1"}
    counts = ["created", "dynamic_win", "dynamic_use", "dynamic_joint"]
    assert [int(line["active"][field]) for field in counts] == [430, 273, 214, 174]
    assert [int(line[p][counts[-1]]) for p in ("random", "full")] == [150, 151]
    print("Stage 30 verified. Both manuscript builds share their scientific sources.")
    print("Checked the supplement, 18 dynamic conditions, 5 planned contrasts and rule histories.")


if __name__ == "__main__":
    validate()
