"""Storage regression check, including a separate Python restart.

Run python -B test_persistence.py. Every pair has one parent and two
separate 48-reading adaptations. A fresh process reloads the resulting
JSON files and replays the six observations used for each recall.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

from ambiguity import make
from check_equivalence import fit, sha
from cwm15 import learn
from persistence import Memory

BASE = Path(__file__).resolve().parent
OUT = BASE / "controls"


def pack(model, probe):
    y = model.predict(probe)
    assert y.shape == (256, 5) and np.isfinite(y).all()
    return [model.keys(), sha(np.asarray(y,dtype="<f8").tobytes())]


def signatures(mem, calls):
    probe = np.random.default_rng(1500801).uniform(-1, 1, (256, 12, 2))
    selections = []
    for transcript in calls:
        it = iter(transcript)
        def replay(x):
            original,y = next(it)
            np.testing.assert_array_equal(x,np.asarray(original).reshape(-1,2))
            return np.asarray(y)
        selections.append(pack(mem.recall(replay, seed=1500802), probe))
        assert next(it, None) is None
    return dict(content=sha(mem.dumps().encode()), source=pack(mem.source, probe),
                parts=[pack(w,probe) for w in mem.parts()], recalls=selections,
                functions=[op.key for op in mem.library])


def store(mem, folder, calls, requests, expected):
    path = folder / f"{len(requests)}.json"
    mem.save(path)
    requests.append(dict(path=str(path), calls=calls))
    expected.append(signatures(mem, calls))


def recall_with_noise(mem, f, seed):
    transcript = []
    noise = np.random.default_rng(seed)
    def observe(x):
        y = f(x)+noise.normal(0.,.06,5)
        transcript.append([x.tolist(), y.tolist()])
        return y
    chosen = mem.recall(observe, seed=1500802)
    assert len(transcript)==6
    return chosen, transcript


def grammar_fixture(scale):
    # These two deliberately simple regression fixtures are software checks,
    # not estimates of whether a discovered function generalizes.
    def observe(u):
        x = y = 0.
        for a,b in u:
            x = .5*x+a+scale*np.sin(5*a)
            y = .4*y+b
        return np.array([x,y,x+y,x-y,.6*x+.3*y])
    return learn(observe,seed=0,budget=192)


def run():
    summaries = {}
    requests, expected = [], []
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as work:
        folder = Path(work)
        for anchored in (False, True):
            cases = accepted = blocked = exact = root_unchanged = 0
            for g in range(16):
                for name, anchor, baseline, a, b in make(g):
                    if anchored != anchor:
                        continue
                    i = int(name=="law")
                    source, info, _, _ = fit(baseline, g, i)
                    mem = Memory(source, info)
                    initial = mem.dumps()
                    calls = []
                    models = []
                    for f in (a, b):
                        changed, audit, _, _ = fit(f, g, i, parent=mem.source)
                        before = mem.dumps()
                        write = mem.accept(changed, audit)
                        assert write == anchor
                        assert (before != mem.dumps()) == write
                        assert not mem.accept(changed, audit)  # duplicate or rejected
                        assert not mem.accept(changed, dict(audit,diagnosis="keep"))
                        assert mem.source.export()==source.export()
                        cases += 1
                        accepted += int(write)
                        blocked += int(not write and audit["diagnosis"]=="undecided")
                        root_unchanged += int(mem.source.keys()==source.keys())
                        models.append(changed)
                    if not anchor:
                        assert initial==mem.dumps()
                    assert len(mem.parts())==(4 if anchor else 1)
                    for f,changed in zip((a,b), models):
                        chosen, obs = recall_with_noise(mem, f, [1500803,g,i])
                        calls.append(obs)
                        reference = changed if anchor else source
                        exact += int(chosen.keys()==reference.keys())
                    store(mem, folder, calls, requests, expected)
            assert cases == root_unchanged == 64
            summaries["positive" if anchored else "negative"] = dict(
                adaptations=cases, accepted=accepted, undecided_blocked=blocked,
                source_unchanged=root_unchanged, calls_per_recall=6,
                recovered_accepted_model=exact if anchored else None,
                returned_only_original=exact if not anchored else None)

        for scale, eligible in ((2.,True),(.05,False)):
            world, info = grammar_fixture(scale)
            assert world.law.op is not None and info["promote"] == eligible
            mem = Memory(world, info)
            assert tuple(op.key for op in mem.library) == ((world.law.op.key,) if eligible else ())
            store(mem, folder, [], requests, expected)
            # The stored predictor and its metadata must not alias caller objects.
            saved = mem.dumps()
            info["losses"].clear()
            assert mem.dumps()==saved
            bad = json.loads(saved)
            bad["data"]["source"]["model"]["state"][0] += .1
            try:
                Memory.loads(json.dumps(bad))
            except ValueError:
                pass
            else:
                raise AssertionError("Modified state went undetected")

        proc = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--reload"],
                              input=json.dumps(requests), text=True, capture_output=True, check=True)
        got = json.loads(proc.stdout)
        assert expected == got
        summaries["restart"] = dict(
            control_snapshots=64, operation_fixtures=2, snapshots_identical=len(got),
            source_prediction_matches=len(got), sequences_per_model=256, horizon=12,
            part_prediction_matches=sum(len(item["parts"]) for item in got),
            recall_prediction_matches=sum(len(item["recalls"]) for item in got),
            approved_ops_restored=len(got[-2]["functions"]),
            unapproved_ops_exported_to_library=len(got[-1]["functions"]))
    summaries["inputs"] = {f:sha((BASE/f).read_bytes()) for f in
                           ("persistence.py","test_persistence.py","cwm15.py","language15.py",
                            "check_equivalence.py","ambiguity.py")}
    data = json.dumps(summaries,sort_keys=True,indent=2,allow_nan=False)
    (OUT/"persistence.json").write_text(data+"\n",encoding="utf8")
    print(data)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if sys.argv[1:]==["--reload"]:
        print(json.dumps([signatures(Memory.load(r["path"]), r["calls"])
                          for r in json.load(sys.stdin)],allow_nan=False))
    else:
        run()
