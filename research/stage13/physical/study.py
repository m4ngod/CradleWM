"""Run module from stage13. All output paths are relative to this directory."""
import os,sys,hashlib,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from . import controls,search
P=Path(__file__).resolve().parent
FILES=['PLAN.md','__init__.py','study.py','search.py','controls.py']
FAMILIES=['repeat','fresh','static','unseen1','unseen2']
def digest(files):
    return {f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in files}
def check(extra):
    assert __debug__
    assert digest(FILES)==json.loads((P/'seal.json').read_text())
    if extra:
        assert digest(['seal.json','bonus.py','bonus.md'])==json.loads((P/'exam.json').read_text())

def plant(family,i):
    """Forward model only. Known experiment matches the stage12 slotted linkage
    for x = 4*channel_0, with arbitrary length replacing fixed eight strokes.
    """
    if family.startswith('unseen'):
        from .bonus import make
        return make(i)[int(family[-1])-1]
    rng=np.random.default_rng((64 if family=='repeat' else 80)+i)
    width=rng.uniform(.7,1.4)
    lever=rng.uniform(1.17,1.32)
    def output(X):
        if family=='static':return X*lever
        h=np.zeros(len(X));out=[]
        for x in X.T:
            h=np.clip(h,x-width,x+width)
            out.append(lever*h)
        return np.stack(out,axis=1)
    return output

def histories(rng,n,t):
    # Half independent controls. Half smooth walks, including deliberate repeats.
    x=rng.uniform(-4.,4.,(n,t))
    m=n//2
    walk=rng.normal(0,.65,size=(m,t-1))
    walk[rng.random((m,t-1))<.2]=0
    for j in range(1,t):
        x[:m,j]=np.clip(x[:m,j-1]+walk[:,j-1],-4,4)
    return x[rng.permutation(n)]

def design(family,i):
    fn=plant(family,i)
    rng=np.random.default_rng([130642,FAMILIES.index(family),i,1])
    X=histories(rng,512,8)
    # A single noisy scalar terminal reading per reset. No trajectories or
    # intermediate measurements cross the acquisition boundary.
    y=fn(X)[:,-1]+rng.normal(0,.35*np.sqrt(2),len(X))
    return X[:384],y[:384],X[384:],y[384:]

def test(family,i):
    rng=np.random.default_rng([130642,FAMILIES.index(family),i,2])
    X=histories(rng,512,8);W=histories(rng,256,128)
    E=np.zeros((2,8));E[:,-2]=[4.,-4.]
    Z=np.zeros((2,128));Z[:,0]=[4.,-4.]
    return dict(short=X,long=W,pulse=E,delayed=Z)

def run(family,i):
    check(family.startswith('unseen'))
    batch=design(family,i)
    r=search.fit(*batch)
    # No physical parameter is available to any estimator.
    f=lambda X:search.predict(r,X)
    refs=dict(learned=f,static=lambda X:search.instant(r['plain'],X),
              leaky=controls.fixed(*batch),kernel8=controls.kernel(*batch),
              erased=lambda X:search.Program(**r['program']).predict(X,True) if r['memory'] else f(X),
              last8=lambda X:f(X[:,-8:]))
    if not family.startswith('unseen'):refs['manual']=controls.expert(*batch[:2])
    # New histories are generated after all fits are committed.
    fn=plant(family,i);tests=test(family,i);stats=[]
    sensor=lambda X:fn(X)[:,-1]
    for name,X in tests.items():
        true=sensor(X)
        for label,pred in refs.items():
            value=pred(X)
            assert np.isfinite(value).all() and value.shape==true.shape
            stats.append(dict(family=family,group=i,probe=name,method=label,
                 mae=float(np.abs(value-true).mean()),rmse=float(np.mean((value-true)**2)**.5),
                 truth_diff=float(true[0]-true[1]) if len(true)==2 else '',
                 predict_diff=float(value[0]-value[1]) if len(true)==2 else ''))
    W=tests['long']
    if r['memory']:
        reg=search.Program(**r['program']);h=reg.trace(W)*reg.gain+reg.intercept
    else:
        h=search.instant(r['plain'],W.reshape(-1,1)).reshape(W.shape)
    np.testing.assert_allclose(h[:,-1],f(W),atol=1.e-12,rtol=0.)
    return (r,stats,transition(family,i,fn(W),h))

def transition(family,i,y,h):
    a=np.abs(np.diff(y,axis=1));b=np.abs(np.diff(h,axis=1))
    # Include all transitions except the initial reset. Report margin separately.
    stay=(a<1.e-10);move=(a>.05)
    return dict(family=family,group=i,hold=int(stay.sum()),hold_ok=int((stay&(b<=.05)).sum()),
                updates=int(move.sum()),update_ok=int((move&(b>.05)).sum()),
                ambiguous=int((~stay&~move).sum()))

def csvout(name,seq):
    with (P/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(seq[0]));w.writeheader();w.writerows(seq)
def trial(key):return run(*key)
def execute(families):
    runs=[(family,i) for family in families for i in range(16)]
    records={f:[] for f in families};allrows=[];trans=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for (family,i),(record,stats,t) in zip(runs,pool.map(trial,runs)):
            records[family].append(record);allrows+=stats;trans.append(t)
            if i==15:print(family,'memory',sum(o['memory'] for o in records[family]),flush=True)
    name='bonus' if families[0].startswith('unseen') else 'primary'
    (P/(name+'.json')).write_text(json.dumps(records,indent=1,allow_nan=False))
    csvout(name+'_scores',allrows);csvout(name+'_steps',trans)
    summarize(allrows,trans,families,name)
def summarize(rows,trans,families,name):
    out=[];comp=[]
    rng=np.random.default_rng(131511)
    draws=rng.integers(0,16,(20000,16))
    for fam in families:
        part=[s for s in trans if s['family']==fam]
        nt=lambda k:sum(int(u[k]) for u in part)
        print(fam,'hold, update',nt('hold_ok')/max(1,nt('hold')),nt('update_ok')/max(1,nt('updates')),flush=True)
        for probe in ('short','long','pulse','delayed'):
            rr=[s for s in rows if s['family']==fam and s['probe']==probe]
            methods=list(dict.fromkeys(q['method'] for q in rr))
            def vals(m,k='mae'):return np.array([float(u[k]) for u in rr if u['method']==m])
            for m in methods:
                v=vals(m);assert len(v)==16
                gaps=probe in ('pulse','delayed')
                out.append(dict(family=fam,probe=probe,method=m,mae=v.mean(),
                     truth_gap=vals(m,'truth_diff').mean() if gaps else '',
                     predicted_gap=vals(m,'predict_diff').mean() if gaps else ''))
                if probe=='long' and m!='learned':
                    diff=vals('learned')-v
                    lo,hi=np.quantile(diff[draws].mean(1),[.025/6,1.-.025/6])
                    comp.append(dict(family=fam,reference=m,diff=diff.mean(),lo=lo,hi=hi,wins=int((diff<0).sum())))
            print(fam,probe,[(m,round(vals(m).mean(),4)) for m in methods],flush=True)
    csvout(name+'_means',out);csvout(name+'_contrasts',comp)
if __name__=='__main__':
    check(len(sys.argv)==1 or 'bonus' in sys.argv)
    if len(sys.argv)==1 or 'primary' in sys.argv:execute(FAMILIES[:3])
    if len(sys.argv)==1 or 'bonus' in sys.argv:execute(FAMILIES[3:])

