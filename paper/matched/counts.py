"""Equal-number sensitivity audit. Run python -B matched/counts.py in the supplement."""
from pathlib import Path
from math import comb
from itertools import combinations
import sys,os,csv,hashlib,json
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
R=D.parent
RAW=D/'private'
RAW.mkdir(exist_ok=True)
for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(RAW)
sys.path.insert(0,str(R/'ablate'))
# sites.py reads its first CLI argument as the path of the immutable model.
sys.argv[1:]=[str(R/'stage10')]
import sites
from runtime import np,boot,ci,expose,acquire,duel,check_prefix,legacy,finish
from growth import design,solve,Proposal,Curve,pick
from bridge.worlds import make
sizes=[(5,1.05),(9,.55),(13,.32),(17,.208)]
def weights(n,k):
    p=np.array([comb(n-i-1,k-1)/comb(n,k) for i in range(n-k+1)])
    assert abs(p.sum()-1)<1.e-12
    return p
def rank(c,y):
    # Vectorized per-site fit, same risk and tie order as growth.pick.
    z,w=c.z,c.w
    scale=np.maximum(.0001,np.sqrt((z*z).mean((1,2))))
    u=z/scale[:,None,None]
    sols=[]
    for n,width in sizes:
        V=(w[...,None]*design(u,n,width)).sum(2)
        power=np.maximum(1.e-10,V.var(1).sum(1)/V.shape[2])
        sols.append(solve(V,y,(.027*power)[:,None,None]))
    cv=np.stack([s[0] for s in sols])
    best=cv.argmin(0)
    order=sorted(range(len(c)),key=lambda i:(cv[best[i],i],best[i],i))
    out=[]
    for i in order:
        j=best[i]; n,width=sizes[j];risk,b,a=sols[j]
        out.append(Proposal(int(i),Curve(float(scale[i]),n,width,b[i].tolist()),1.,0.,float(a[i]),float(risk[i])))
    assert out[0].export()==pick(c,y)['grow'].export()
    return out
def trial(d,indices):
    pool,measure,rx,review,seen,done=expose(d,48)
    ids,y=acquire(pool,measure,48)
    alarm=check_prefix(pool,ids,y)[0]
    old,extra=legacy(pool,ids,y)
    models={key:rank(c,y) for key,c in sites.contexts(pool[ids],indices)}
    probs={key:weights(len(v),63) for key,v in models.items()}
    pending={key:[m.call(c) for m in models[key][:len(probs[key])]] for key,c in sites.contexts(rx,indices)}
    inc,held=finish(old,extra,rx,review)
    assert len(done)==1 and ids==seen
    base=inc(rx)
    approved={key:[bool(alarm and duel(q,base,held)) for q in values] for key,values in pending.items()}
    test=d['x'][208:464];truth=d['y'][208:464];ref=inc(test)
    def metrics(v,ok):
        e=v-truth
        return [float(abs(e).mean()),float(np.linalg.norm(e)<=.2*np.linalg.norm(truth)),float(ok)]
    rows={}
    for key,c in sites.contexts(test,indices):
        stats=np.array([metrics(m.call(c) if ok else ref,ok) for m,ok in zip(models[key],approved[key])])
        rows[key]=stats[0].tolist()
        if key=='program':
            rows['uniform63']=(probs[key]@stats).tolist()
    return rows
def group(g):
    idx=sites.site_lists();idx={key:idx[key] for key in ('generic','program')}
    assert [len(v) for v in idx.values()]==[63,165]
    d=make(g)
    values={name:[trial(q,idx) for q in d[name]] for name in ('source','target')}
    (RAW/f'{g}.json').write_text(json.dumps(values),encoding='utf8')
    return values
def read(name):
    with name.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(name,rr):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    print((D/name).read_text('utf8'))
def analyze(records):
    ref={(r['role'],r['arm']):r for r in read(R/'ablate/site_means.csv')}
    summary=[];pairs=[]
    B=boot(32,411203)
    for name in ('source','target'):
        scores={}
        for arm in ('generic','uniform63','program'):
            Z=np.array([[o[arm] for o in g[name]] for g in records])
            assert Z.shape==(32,4,3)
            scores[arm]=Z[:,:,0].mean(1)
            mae,recovery,adoption=Z.mean((0,1))
            if arm!='uniform63':
                r=ref[name,arm]
                assert abs(mae-float(r['mae']))<1.e-8
                assert abs(recovery*128-int(r['recovery']))<1.e-8
                assert abs(adoption*128-int(r['accepted']))<1.e-8
            summary.append(dict(domain=name,arm=arm,n=128,mae=round(mae,9),rate=round(recovery,9),adoption=round(adoption,9)))
        z,lo,hi=ci(B,scores['generic']-scores['uniform63'],2)
        pairs.append(dict(domain=name,contrast='generic_minus_uniform63',mae_gain=z,low=lo,high=hi))
    write('means.csv',summary);write('gains.csv',pairs)
def check():
    sites.check()
    assert json.loads((D/'lock.json').read_text())=={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['counts.py','PLAN.md','../ablate/sites.py','../ablate/site_means.csv']}
    for k in range(1,9):
        winners=[min(c) for c in combinations(range(8),k)]
        assert np.allclose(np.bincount(winners)/len(winners),weights(8,k),atol=1.e-15,rtol=0)
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(max_workers=8) as pool:
        rr=[]
        for value in pool.map(group,range(32)):
            rr.append(value)
            if len(rr)%8==0:print('completed',len(rr),flush=True)
    analyze(rr)
