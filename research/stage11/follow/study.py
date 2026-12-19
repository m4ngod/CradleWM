"""Precommitted post-A follow-up. Use python -B -m follow.study run."""
from run import *
from . import fresh,derive
from pathlib import Path
import incumbent
D=P/'follow'
def locks():
    validate()
    files=digest([P/'lock.json',P/'exam.lock',P/'simulation.json',*sorted(D.glob('*.py')),D/'PLAN.md'])
    return files
def check():
    assert locks()==json.loads((D/'freeze.json').read_text())['files']
def fit(x,y,rx,memory):
    a=incumbent.fit(x,y)
    rule,info=invent.train(x,y,a)
    s=invent.search(x,y,True);sp=invent.search(x[:36],y[:36],True)
    e=invent.error(sp.predict,x[36:],y[36:])
    h=houdini.fit(x,y)
    raw=rule.predict
    f=dict(old=a.full,cwm=raw if info['propose'] else a.full,open=raw,serial=s.predict,
           auto=raw if info['forecast_error']<e else s.predict,houdini=h.predict,kernel=a.kernel)
    detail=dict(graph=rule.export(),h=h.export(),gate=info,serial=s.export(),auto_graph=f['auto'] is raw)
    if memory is not None:
        lib,hm=memory
        detail['available']=lib is not None
        for key in ['induced','closed','random']:
            if lib is None:
                f[key]=raw
            else:
                q=derive.install(lib,rule,x,y,key)
                f[key]=q.predict
                detail[key]=q.export()
        h2=houdini.fit(x,y,hm) if hm is not None else h
        f['h_reuse']=h2.predict
        detail['h_reuse']=h2.export()
    offers={k:q(rx) for k,q in f.items()}
    detail['offers']={k:q.tolist() for k,q in offers.items()}
    def decide(ry):
        b=offers['old'];accept=incumbent.duel(b,np.zeros(16),ry)
        if not accept:b=np.zeros(16)
        wins={k:incumbent.duel(v,b,ry) for k,v in offers.items()}
        base=f['old'] if accept else zero
        deployed={k:(v if wins[k] else base) for k,v in f.items()}
        edit=derive.propose(rule,x,y) if wins['open'] else None
        hm=h.export() if wins['houdini'] else None
        detail.update(base=accept,edit=edit,review=ry.tolist(),wins=wins)
        return deployed,detail,(edit,hm)
    return decide
def group(g):
    check()
    rows=[];log=[]
    for j,(name,kind,src,dst) in enumerate(fresh.make(g)):
        if kind not in ('recombine','joint','null'):continue
        memory=None
        for role,sensor in [('source',src),('target',dst)]:
            rng=np.random.default_rng([11734016,g,j,int(role=='target')])
            X=rng.uniform(-1.,1.,(464,8,3));eps=rng.normal(0,.35*np.sqrt(2),208)
            x=X[:48];y=sensor(x)+eps[:48];rx=X[192:208]
            submit=fit(x,y,rx,memory)
            f,d,memory=submit(sensor(rx)+eps[192:])
            tx=X[208:];true=sensor(tx)
            log.append(dict(group=g,family=name,role=role,**d))
            for k,v in f.items():
                pred=v(tx)
                assert np.isfinite(pred).all() and pred.shape==(256,)
                rows.append(dict(group=g,family=name,kind=kind,role=role,arm=k,mae=float(abs(pred-true).mean()),
                                 hit=int(np.linalg.norm(pred-true)<=.2*np.linalg.norm(true)),hash=hasharray(pred),
                                 admit=int(d['wins'][k]),nonzero=int(v is not zero)))
    (P/'private'/f'follow{g}.json').write_text(dump(dict(rows=rows,logs=log)),encoding='utf8')
    return g
def summarize():
    from collections import defaultdict
    check()
    out=P/'results'
    def table(name,values):
        with (out/('b_'+name+'.csv')).open('w',encoding='utf8',newline='') as w:
            z=csv.DictWriter(w,fieldnames=list(values[0]));z.writeheader();z.writerows(values)
    co=defaultdict(list);outputs=[];logs=[];edits=[]
    for g in range(16,48):
        obj=json.loads((P/'private'/f'follow{g}.json').read_text('utf8'))
        rr=obj['rows'];outputs+=rr;logs+=obj['logs']
        for r in rr:
            if r['kind']!='null':co[r['role'],r['arm'],g].append(r)
    table('objects',outputs)
    grid={};means=[]
    for role,k in sorted({(r,a) for r,a,g in co}):
        dat=[co[role,k,g] for g in range(16,48)]
        assert all(len(z)==4 for z in dat)
        grid[role,k]=np.array([[r['mae'] for r in z] for z in dat]).mean(1)
        means.append(dict(role=role,arm=k,mae=grid[role,k].mean(),n=128,
            hits=sum(r['hit'] for z in dat for r in z),admit=sum(r['admit'] for z in dat for r in z)))
    table('means',means)
    ix=np.random.default_rng(110936).integers(0,32,size=(20000,32))
    tests=[(r,a,b) for r in ('source','target') for a,b in
           [('open','cwm'),('auto','cwm'),('auto','houdini')]]
    tests.extend([('target','induced',b) for b in ('closed','random','open')])
    outrows=[]
    for r,a,b in tests:
        d=grid[r,a]-grid[r,b]
        lo,hi=np.quantile(d[ix].mean(1),[.025/len(tests),1.-.025/len(tests)])
        outrows.append(dict(role=r,arm=a,reference=b,diff=d.mean(),lo=lo,hi=hi))
    table('tests',outrows)
    s={(q['group'],q['family']):q for q in logs if q['role']=='source'}
    rr={(v['group'],v['family'],v['arm']):v['mae'] for v in outputs if v['role']=='target'}
    for q in logs:
        if q['role']!='target' or not q['available']:continue
        g=q['group'];family=q['family'];a=s[g,family]['edit']
        edits.append(dict(group=g,family=family,context=a['body'],fork=int(a['fork']),bypass=a['bypass'],
                     admit=int(q['wins']['induced']),caller=' + '.join(q['induced']['programs']),
                     **{k:rr[g,family,k] for k in ('open','closed','random','induced')}))
    if edits:table('edits',edits)
    print('eligible',len(edits),'adopt',sum(r['admit'] for r in edits))
    print((out/'b_tests.csv').read_text())
if __name__=='__main__':
    check()
    if sys.argv[1]=='run':
        assert not list((P/'private').glob('follow*.json'))
        with ProcessPoolExecutor(max_workers=16) as ex:
            for job in as_completed([ex.submit(group,g) for g in range(16,48)]):print(job.result(),end=' ',flush=True)
    summarize()

