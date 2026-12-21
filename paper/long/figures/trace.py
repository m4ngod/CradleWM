"""Run here with the original stage15/ directory two levels above this file."""
from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]/'research'/'stage15'))
from joint15 import setup_h,integrity
from transfer15 import load
from run15 import P,write
import numpy as np
integrity()
_,cases=setup_h(0)
log=[x for x in map(json.loads,(P/"results/h/programs.jsonl").read_text().splitlines()) if x["index"][:2]==[0,8]]
u=np.zeros((1,12,2))
u[0,0,0]=1.
rows=[]
for r in log:
    tag=r["index"][2]
    if tag=="source":
        continue
    assert r["record"]["diagnosis"]==tag
    world=load(r["record"]["export"])
    sensor=next(t[-1] for t in cases if t[1]==8 and t[3]==tag)
    for t in range(13):
        actions=u[:,:t]
        true=sensor(actions)[0]
        forecast=world.predict(actions)[0]
        for j in (0,1):
            rows.append(dict(tag=tag,probe=j,step=t,simulator=true[j],prediction=forecast[j]))
assert len(rows)==104
write(here/"trace.csv",rows)

