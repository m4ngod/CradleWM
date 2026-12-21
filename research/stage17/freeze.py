from pathlib import Path
import json,hashlib,sys
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(names,target,save):
    manifest={f.relative_to(P).as_posix():sha(f) for f in names}
    if save:
        with target.open("x",encoding="utf8",newline="\n") as f:f.write(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    if json.loads(target.read_text())!=manifest:
        raise RuntimeError("Changed after lock "+target.name)
    return sha(target)
def verify(worlds=False,save=""):
    if not __debug__: raise RuntimeError("Assertions required")
    files=[P/f for f in ("PLAN.md","freeze.py","run17.py")]
    files+=sorted(p for name in ("src","previous") for p in (P/name).glob("*") if p.is_file())
    root=check(files,P/"learner.lock",save=="learner")
    if worlds:
        exam=[P/"learner.lock"]+[P/"worlds"/("panel_"+c+".py") for c in "abcd"]
        return root,check(exam,P/"worlds.lock",save=="worlds")
    return root
if __name__=="__main__":
    arg=sys.argv[1] if len(sys.argv)>1 else ""
    print(verify(arg=="worlds" or (P/"worlds.lock").exists(),arg))



