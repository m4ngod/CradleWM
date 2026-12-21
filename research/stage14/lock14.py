"""Seal and recheck the named sources, including the public predecessor."""
from pathlib import Path
import hashlib
import json
import sys
from baselines import BASE
P = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()


def evidence(lock=False, exam=False):
    dst = P / ("exam.lock" if exam else "learner.lock")
    if exam:
        items = {"exam14.py":sha(P/"exam14.py"),"learner.lock":sha(P/"learner.lock")}
    else:
        items = {n:sha(P/n) for n in ("PLAN.md","lock14.py","cwm14.py","baselines.py")}
        for f in sorted(BASE.rglob("*")):
            if f.is_file() and (f.suffix == ".py" or f.name in ("operators.json","lock.json")):
                items["stage11/"+f.relative_to(BASE).as_posix()] = sha(f)
    if lock:
        with dst.open("x", encoding="utf8", newline="\n") as out:
            out.write(json.dumps(items, sort_keys=True, indent=2)+"\n")
    if items != json.loads(dst.read_text("utf8")):
        raise RuntimeError(f"Drift in {dst.name}")
    return sha(dst)


if __name__ == "__main__":
    print("learner", evidence("--freeze" in sys.argv))
    if "--exam" in sys.argv or (P/"exam.lock").exists():
        print("exam", evidence("--exam" in sys.argv, True))
