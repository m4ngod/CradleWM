"""Replay the two site restrictions. Requires the unchanged stage-ten distribution."""
import os,sys,types,hashlib,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
BASE=Path(__file__).resolve().parent
PRIVATE=BASE/'private'
PRIVATE.mkdir(exist_ok=True)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(PRIVATE)
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else BASE.parents[1]/'stage10'
sys.path.insert(0,str(ROOT))
from runtime import np,acquire,check_prefix,finish,legacy,duel,expose,ci,boot
from study import check
from bridge import worlds
from growth import pick
import sites10 as s
ROLES=('source','target')
FILTERS={'full':('internal','readout','local'),'generic':('local',),'program':('internal','readout')}

def site_lists():
    x=np.zeros((1,8,3))
    raw=s.all_sites(x)
    indices={}
    for name,tags in FILTERS.items():
        ids=[i for i,row in enumerate(raw) if row[3] in tags]
        def filtered(x):
            return [row for row in s.all_sites(x) if row[3] in tags]
        # Run the very same uncached canonical() code over the filtered raw list.
        canonical=types.FunctionType(s.canonical.__wrapped__.__code__,dict(vars(s),all_sites=filtered))
        indices[name]=tuple(ids[j] for j in canonical())
    assert indices['full']==s.canonical()
    return indices

def contexts(x,idx):
    raw=s.all_sites(x)
    for name,ix in idx.items():
        entries=[raw[j] for j in ix]
        yield name,s.Context(np.stack([a[1] for a in entries]),np.stack([a[2] for a in entries]),[(a[0],a[3]) for a in entries])

def train(pool,measure,rx,read,idx):
    ids,y=acquire(pool,measure,48)
    alarm=check_prefix(pool,ids,y)[0]
    base,extra=legacy(pool,ids,y)
    proposals={k:pick(c,y)['grow'] for k,c in contexts(pool[ids],idx)}
    pending={k:proposals[k].call(c) for k,c in contexts(rx,idx)}
    incumbent,held=finish(base,extra,rx,read)
    ref=incumbent(rx)
    accepted={k:int(alarm and duel(v,ref,held)) for k,v in pending.items()}
    return ids,incumbent,proposals,accepted,int(alarm)

def one(d,idx):
    pool,measure,rx,read,seen,done=expose(d,48)
    ids,inc,proposals,accepted,alarm=train(pool,measure,rx,read,idx)
    assert ids==seen and len(ids)==48 and done
    x=d['x'][208:]
    forecasts={'s9':inc(x)}
    for k,c in contexts(x,idx):
        forecasts[k]=proposals[k].call(c) if accepted[k] else forecasts['s9']
    truth=d['y'][208:]
    rows={}
    for k,v in forecasts.items():
        assert v.shape==truth.shape==(304,) and np.isfinite(v).all()
        e=v-truth
        rows[k]=dict(mae=float(abs(e[:256]).mean()),shift=float(abs(e[256:]).mean()),
            recovery=int(np.linalg.norm(e[:256])<=.2*np.linalg.norm(truth[:256])),
            accepted=accepted.get(k,0),alarm=alarm)
    return rows

def group(g):
    idx=site_lists()
    data=worlds.make(g)
    rows={r:[one(d,idx) for d in data[r]] for r in ROLES}
    assert all(len(cases)==4 for cases in rows.values())
    (PRIVATE/f'group{g:02d}.json').write_text(json.dumps(rows),encoding='utf8')
    return rows

def save(filename,rows):
    with (BASE/filename).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print((BASE/filename).read_text('utf8'),flush=True)

def analyze(records,counts):
    b=boot(32,39185)
    out=[];pairs=[]
    with (ROOT/'out/results.csv').open(encoding='utf-8-sig') as f:
        ref={(r['role'],r['arm'],r['metric']):float(r['mean']) for r in csv.DictReader(f) if r['law']=='all'}
    for role in ROLES:
        data={}
        for name in ['s9',*FILTERS]:
            metrics={m:np.array([[row[name][m] for row in rec[role]] for rec in records]) for m in ('mae','shift','recovery','accepted','alarm')}
            data[name]=metrics['mae']
            if name in ('s9','full'):
                arm='v964' if name=='s9' else 'grow64'
                for m,v in metrics.items():
                    assert abs(ref[role,arm,m]-v.mean())<1e-8,(role,name,m,v.mean(),ref[role,arm,m])
            out.append(dict(role=role,arm=name,sites=counts.get(name,0),groups=32,objects=128,
                mae=round(metrics['mae'].mean(),9),shift=round(metrics['shift'].mean(),9),
                **{m:int(metrics[m].sum()) for m in ('recovery','accepted','alarm')}))
        for name in ('generic','program'):
            diff=data[name]-data['full']
            mu,lo,hi=ci(b,diff.mean(1),4)
            pairs.append(dict(role=role,restriction=name,reference='full',groups=32,objects=128,correction=4,
                delta=mu,low=lo,high=hi,full_wins=int((diff>1e-9).sum()),full_losses=int((diff< -1e-9).sum())))
    save('site_means.csv',out);save('site_pairs.csv',pairs)

if __name__=='__main__':
    check()
    manifest={f:hashlib.sha256((BASE/f).read_bytes()).hexdigest() for f in ('PLAN.md','sites.py')}
    lock=BASE/'sites_lock.json'
    if not lock.exists():lock.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    assert manifest==json.loads(lock.read_text('utf8'))
    counts={k:len(v) for k,v in site_lists().items()}
    print(counts,'shared:',counts['generic']+counts['program']-counts['full'],flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        records=[]
        for rows in ex.map(group,range(32)):
            records.append(rows)
            if len(records)%4==0:print('completed',len(records),flush=True)
    analyze(records,counts)
