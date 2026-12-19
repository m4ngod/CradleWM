from pathlib import Path
import sys,os,csv,json,hashlib
from concurrent.futures import ProcessPoolExecutor
base=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base.parent/'stage10'
sys.path.insert(0,str(root))
raw=base/'private'; raw.mkdir(exist_ok=True)
for k in ['TMP','TEMP','TMPDIR']:os.environ[k]=str(raw)
from study import check, np, export_shape, run, boot, ci
from bridge.worlds import make

def trial(g):
    check()
    data=make(g)
    frozen=[]
    for j,d in enumerate(data['source']):
        arm,m=run(d,48)
        if m['used']['grow']:frozen.append((j,export_shape(arm['grow'])[0]))
    np.random.default_rng([188132,g]).shuffle(frozen)
    bank=[u for _,u in frozen]
    results=[]
    for j,(orig,other) in enumerate(zip(data['target'],data['altered'])):
        assert all(np.array_equal(orig[k],other[k]) for k in ['x','noise'])
        cases={'target':orig,'altered':other}
        runs={name:run(d,24,bank) for name,d in cases.items()}
        a,b=[r[1]['ids'] for r in runs.values()]
        assert a[:16]==b[:16] and set(a)!=set(b)
        for policy,original in runs.items():
            ids=original[1]['ids']
            for name,d in cases.items():
                pred,info=original if policy==name else run(d,24,bank,actions=ids)
                assert ids==info['ids']
                x=d['x'][208:464];truth=d['y'][208:464]
                cold,warm=[float(np.mean(abs(pred[k](x)-truth))) for k in ['grow','memory']]
                results.append(dict(group=g,law=j,policy=policy,mechanism=name,adopt=info['used']['memory'],
                    cold=cold,warm=warm,better=int(warm<cold-1.e-9),worse=int(warm>cold+1.e-9)))
    (raw/f'group{g}.json').write_text(json.dumps(results),encoding='utf8')
    return results

def analyze(rows):
    B=boot(32,201220)
    records=[];paired=[]
    for policy in ['target','altered']:
        v=[]
        for name in ['target','altered']:
            rr=[z for z in rows if z['policy']==policy and z['mechanism']==name]
            assert len(rr)==128
            v.append(np.array([q['adopt'] for q in rr]).reshape(32,4).mean(1))
            records.append(dict(policy=policy,mechanism=name,n=len(rr),adoptions=sum(q['adopt'] for q in rr),
                cold=round(np.mean([q['cold'] for q in rr]),9),warm=round(np.mean([q['warm'] for q in rr]),9),
                better=sum(q['better'] for q in rr),worse=sum(q['worse'] for q in rr)))
        diff,lo,hi=ci(B,v[0]-v[1],2)
        paired.append(dict(policy=policy,correction=2,rate_difference=diff,low=lo,high=hi))
    assert records[0]['adoptions']==47 and records[-1]['adoptions']==1
    assert abs(records[0]['warm']-.393314387)<1.e-8
    for name,content in [('replay',records),('intervals',paired)]:
        p=base/(name+'.csv')
        with p.open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(content[0]));w.writeheader();w.writerows(content)
        print(p.read_text('utf8'),flush=True)
if __name__=='__main__':
    check()
    lock=base/'lock.json'
    assert json.loads(lock.read_text('utf8'))=={f:hashlib.sha256((base/f).read_bytes()).hexdigest() for f in ['PLAN.md','replay.py']}
    with ProcessPoolExecutor(max_workers=9) as pool:
        rows=[row for seq in pool.map(trial,range(32)) for row in seq]
    analyze(rows)
