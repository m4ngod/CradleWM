"""Freeze the learner before task writing. Record each independent simulator once."""
import hashlib
from pathlib import Path
import sys,json

ROOT=Path(__file__).resolve().parent

def check(name="learner",freeze=False):
    files={"learner":["PLAN.md","language15.py","cwm15.py","lock15.py"],
           "a":["learner.lock","exam_a.py"],"b":["learner.lock","exam_b.py"]}[name]
    data={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in files}
    p=ROOT/(name+".lock")
    if freeze:
        with p.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(data,sort_keys=True,indent=2)+"\n")
    if json.loads(p.read_text("utf8"))!=data:
        raise RuntimeError("Files changed since lock: "+name)
    return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=="__main__":
    for name in ["learner","a","b"]:
        if name in sys.argv or (ROOT/(name+".lock")).is_file():
            print(name,check(name,name in sys.argv))

