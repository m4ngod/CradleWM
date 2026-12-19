"""After the main scores, replay the same untuned memory policy on harder late devices.
Five-form study shares two new and one early apparatus. Choose queue as first delayed task.
"""
from stress.study import world,check
from study import *
import csv
def one(g):
    return value.evaluate(g,[world(g,k) for k in (1,3,4)])
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows=sum(pool.map(one,range(16)),[])
    write(R/'late_events.csv',rows)
    files=analyze(list(csv.DictReader((R/'cases.csv').open())),rows)
    for k in ('costs','value'):
        for v in files[k]:print(*[round(t,5) if isinstance(t,float) else t for t in v.values()])
        write(R/('late_'+k+'.csv'),files[k])

