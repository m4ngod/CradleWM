"""Clean test responses are first computed after the forecasts are sealed."""
from run20 import *
from statistics import mean
import csv
def write(p,data):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in data for k in v)),lineterminator='\n')
        w.writeheader();w.writerows(data)
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def strict(a,*b):
    ref=min(b)
    return int(a<=min(ref-.05,.90*ref))
def identity(name,g):
    if name=='return':name='abcd'[g%4]
    if name=='novel':return 'n','n'
    if name=='partial':return 'c','p'
    return name[0],name[-1]
def score(job):
    root,q,c,g=job
    sid=c+str(g);path=Path(root)/q/sid
    seq=curriculum(c,g)
    logs=[json.loads(z) for z in (path/'log.jsonl').read_text(encoding='utf8').splitlines()]
    res=[]
    with np.load(path/'pred.npz',allow_pickle=False) as z:
        for k,(role,dev) in enumerate(seq):
            if k<4:continue
            d=logs[k]
            mix=role in ('ab','cd')
            action=d['chosen']['name'];src=d['chosen']['src']
            used=action in PAIR
            tags=[seq[i][0] for i in src]
            r=dict(condition=q,panel=c,stream=sid,visit=k,role=role,n=d['n'],mix=int(mix),
              method=action,source=','.join(map(str,src)),origins=','.join(tags),
              used=int(used),aligned=int(action in ('bridge','wire')),
              exact=int(mix and used and tags==list(role)),
              correct=int(mix and used and identity(tags[0],g)[0]==role[0] and identity(tags[1],g)[1]==role[1]),
              rotation=d.get('rotation_delta',''),risk=d['chosen']['risk'],solo_risk=d['controls']['single']['risk'])
            for h in (8,32):
                t=probes(c,g,k,CONDITIONS[q][1],h)
                truth=dev(t)
                for name in z.files:
                    ix,a,hh=name.split('_',1)[0],name.split('_',1)[1].rsplit('_',1)[0],name.rsplit('_',1)[1]
                    if int(ix)==k and int(hh)==h:
                        r[a+hh]=mae(z[name],truth)
            r['gain']=r['single8']-r['cwm8']
            r['cost']=4+8*d['n']
            r['better']=int(r['gain']>1e-10)
            r['harm']=int(r['gain']< -1.e-10)
            r['both']=r['correct']*strict(r['cwm8'],r['drop_r8'],r['drop_d8'])
            r['strict']=r['correct']*strict(r['cwm8'],*[r[a+'8'] for a in
                      ('single','stage19','cold','either','sysid','direct','drop_r','drop_d')])
            r['strict_bridge']=r['strict']*int(action=='bridge')
            res.append(r)
    return res
def bucket(rows,cond,what):
    return [r for r in rows if r['condition']==cond and
            (what=='all' or (what=='mixed' and int(r['mix'])) or
             (what=='nonmixed' and not int(r['mix'])) or what==r['role'])]
def primary(rows):
    arms=[('mixed','cwm','8',x) for x in ('single','stage19','cold','sysid','direct','rewire')]
    arms+=[('mixed','cwm','32','single'),('nonmixed','cwm','8','single'),
           ('mixed','ideal','8','uncalibrated'),('mixed','ideal','8','receiver'),
           ('mixed','ideal','8','reversed'),('mixed','ideal','8','linear')]
    out=[]
    indices=sd(20211701).integers(0,8,(20000,4,8))+8*np.arange(4)[None,:,None]
    for group,arm,h,b in arms:
        zz=bucket(rows,'three',group)
        def agg(x):
            return np.array([mean(float(r[x+h]) for r in zz if r['stream']==c+str(g))
                        for c in 'efgh' for g in range(8)])
        a,ref=agg(arm),agg(b)
        d=a-ref
        lo,hi=np.quantile(d[indices].mean((1,2)),[.025/12,1-.025/12])
        out.append(dict(what=group,method=arm,ref=b,h=h,cwm=a.mean(),base=ref.mean(),diff=d.mean(),
                   lo=lo,hi=hi,win=int((d< -1.e-10).sum()),tie=int((abs(d)<=1e-10).sum()),
                   loss=int((d>1.e-10).sum())))
    return out
def summarize(rows,out):
    group=[]
    flags='used aligned exact correct better harm both strict strict_bridge'.split()
    for q in CONDITIONS:
        for what in ['mixed','nonmixed','all','ab','cd','partial','return','novel']:
            for panel in ('all',*'efgh'):
                t=[r for r in bucket(rows,q,what) if panel in ('all',r['panel'])]
                cols=[k for k in rows[0] if k.endswith(('8','32'))]
                if what in ('mixed','ab','cd'):
                    cols=[k for k in t[0] if k.endswith(('8','32')) and t[0][k]!='']
                v=dict(condition=q,scope=what,panel=panel,count=len(t))
                v.update({k:sum(int(r[k]) for r in t) for k in flags})
                v.update({a:sum(r['method']==a for r in t) for a in PAIR})
                v.update({k:mean(float(r[k]) for r in t) for k in cols if all(r.get(k,'')!='' for r in t)})
                group.append(v)
    write(out/'summary.csv',group)
    write(out/'primary.csv',primary(rows))
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
    locks=check()
    assert manifest(root)==json.loads((root/'forecasts.lock').read_text())
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=[r for block in pool.map(score,jobs(root)) for r in block]
    assert len(rows)==480 and check()==locks
    assert manifest(root)==json.loads((root/'forecasts.lock').read_text())
    write(out/'scores.csv',rows)
    summarize(rows,out)
    (out/'inputs.json').write_text(encode(dict(locks=locks,predictions=sha(root/'forecasts.lock'))))
    print('PASS',len(rows),'test visits')

