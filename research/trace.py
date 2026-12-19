"""Replay Appendix Y against the saved programs and check reachable behavior."""
from collections import deque
import json
from pathlib import Path
import sys

STAGE = Path(__file__).resolve().parent / "stage13"
sys.path.insert(0, str(STAGE))
from discover import Program
from stress.extra import make


def first_error(prog, go, out):
    """Breadth-first search of the reachable product, with a shortest witness."""
    start = (tuple(prog.start), 0)
    pending = deque([(start, ())])
    seen = {start}
    while pending:
        (code, state), history = pending.popleft()
        for button in range(len(go[state])):
            nxt, pred = prog.step(code, button)
            word = history + (button,)
            if pred != out[state][button]:
                return word
            pair = (nxt, go[state][button])
            if pair not in seen:
                pending.append((pair, word))
                seen.add(pair)
    return None


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    records = json.loads((STAGE / "results/extra_programs.json").read_text("utf8"))
    selected = {(r["group"], r["family"], r["method"]): Program(**r["program"])
                for r in records if r["method"] in ("adaptive", "fixed10")}
    assert len(selected) == 64
    for family, label, expected in [(3, "Dispenser", 14), (4, "Pottery", 0)]:
        for method, count in [("adaptive", 16), ("fixed10", expected)]:
            solved = sum(first_error(selected[g, family, method], *make(g, family - 3)) is None
                         for g in range(16))
            print(f"{label:10s} {method:8s} {solved}/16 exact")
            assert solved == count

    # Group zero has button order shape, glaze, paint, unload, fire.
    go, out = make(0, 1)
    for name, second, grade in [("Painted", 2, 1), ("Plain", 1, 2)]:
        print(f"\n{name:8s} action   adaptive registers   actual adaptive fixed10")
        state = 0
        adaptive = selected[0, 4, "adaptive"]
        fixed = selected[0, 4, "fixed10"]
        a, f = adaptive.start, fixed.start
        for button, expected in zip((0, second, 4, 1, 3), (1, 0, 1, 1, grade)):
            a, pred = adaptive.step(a, button)
            f, baseline = fixed.step(f, button)
            truth = out[state][button]
            state = go[state][button]
            print(f"{'':10s}{button}      {a!s:20s} {truth:4d} {pred:7d} {baseline:7d}")
            assert truth == expected == pred
            assert baseline == (2 if button == 3 else truth)
        assert state == 0 and tuple(adaptive.start) == a


if __name__ == "__main__":
    main()
