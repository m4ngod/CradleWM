"""Post hoc, paired descriptive intersections. No fitting or test selection."""
from pathlib import Path
import sys,csv
from collections import defaultdict
p=Path(sys.argv[1])
def rows(f):
    with f.open(newline='',encoding='utf8') as fh:yield from csv.DictReader(fh)
data=defaultdict(dict)
for row in rows(p/'results.csv'):
    if row['mode']=='1':
        key='-'.join(row[k] for k in ('f','j','r','mode'))
        assert row['arm'] not in data[key]
        data[key][row['arm']]=row
n=len(data)
assert n in (96,432) and all(len(r)==18 for r in data.values())
success={a:{k for k,v in data.items() if int(v[a]['loop'])} for a in next(iter(data.values()))}
strict={k for k,v in data.items() if int(v['active_edit']['strict'])}
fresh={x['id'] for x in rows(p/'stats'/'dynamic_trace.csv') if x['policy']=='active' and int(x['dynamic_joint'])}
assert fresh<=strict<=success['active_edit']
for v in data.values():
    assert len({v[z+'_freeze']['R'] for z in ('active','random','full')})==1 or n==96
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('condition,comparator,n,both,A_only,B_only,neither'.split(','))
for label,A in [('new',fresh),('strict',strict),('any',success['active_edit']),('all_dynamic_offers',success['active_create'])]:
    for b in ('active_instant','active_reset','active_before','active_reselect','active_prior','active_freeze','random_edit','full_edit'):
        B=success[b]
        w.writerow((label,b,n,len(A&B),len(A-B),len(B-A),n-len(A|B)))
