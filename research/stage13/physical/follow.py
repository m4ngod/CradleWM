"""Targeted fresh-draw extension. See FOLLOW.md for the original negative results."""
from .study import *
from .adaptive import choose,predict,options,challenge,reconsider
from .bonus import make
CATEGORIES=['spring','hydraulic','slot','first','instant']
def device(family,i):
    j=i+16
    if family in ('spring','hydraulic'):return make(j)[int(family=='hydraulic')]
    if family=='slot':return plant('fresh',j)
    if family=='instant':return plant('static',j)
    rng=np.random.default_rng(722516+i)
    gain=rng.uniform(.85,1.25);ret=rng.uniform(.38,.72)
    def response(X):
        z=np.zeros(len(X));log=[]
        for x in X.T:
            z=ret*z+(1-ret)*gain*x
            log.append(z)
        return np.stack(log,axis=1)
    return response

def batch(family,i):
    fn=device(family,i)
    rng=np.random.default_rng([131201,CATEGORIES.index(family),i])
    X=histories(rng,512,8)
    y=fn(X)[:,-1]+rng.normal(0,.35*np.sqrt(2),512)
    return X[:384],y[:384],X[384:],y[384:]

def long_test(family,i):
    return histories(np.random.default_rng([131202,CATEGORIES.index(family),i]),256,128)

def extra(old,i,base,fn):
    rng=np.random.default_rng([131203,i])
    prefix=rng.uniform(-4.,4.,(192,5))
    P=np.column_stack((prefix[:,:4],np.repeat(prefix[:,4:],44,axis=1)))
    noise=rng.normal(0,.35*np.sqrt(2),192)
    models=options(old,*base[:2])
    records={}
    for name,active in [('passive',False),('active',True)]:
        ids=challenge(models,P,active) if models else np.arange(16)
        assert len(set(ids))==16
        obs=fn(P[ids])[:,-1]+noise[ids]
        win=reconsider(models,P[ids],obs) if models else 0
        records[name]=dict(indices=ids.tolist(),choice=win,program=models[win].export() if models else None)
    t=np.zeros((2,256));t[:,0]=[4.,-4.]
    x=rng.uniform(-4.,4.,(512,3))
    slow=np.column_stack((x[:,:2],np.repeat(x[:,2:],254,axis=1)))
    r=[]
    for kind,A in [('delay',slow),('pulse',t),('normal',long_test('slot',i))]:
        truth=fn(A)[:,-1]
        for label in ('base','passive','active'):
            if label=='base' or not models:pred=search.predict(old,A)
            else:pred=models[records[label]['choice']].predict(A)
            r.append(dict(group=i,probe=kind,method=label,candidates=len(models),
                changes=0 if label=='base' else int(records[label]['choice']!=0),
                mae=float(abs(truth-pred).mean()),gap=float(pred[0]-pred[1]) if kind=='pulse' else '',
                truegap=float(truth[0]-truth[1]) if kind=='pulse' else ''))
    return records,r

def simulate(key):
    check(True)
    assert digest(['adaptive.py','follow.py','FOLLOW.md','exam.json'])==json.loads((P/'follow.lock').read_text())
    family,i=key;fn=device(family,i)
    data=batch(family,i)
    result=choose(*data)
    programs=result['pool'];best=programs[result['selected']]
    ker=controls.kernel(*data)
    X=long_test(family,i);y=fn(X)[:,-1]
    estimates=dict(learned=predict(best,X),tree=search.predict(result['old'],X),
                   kernel=ker(X),static=predict(programs[0],X))
    for j in range(1,5):estimates['linear'+str(j)]=predict(programs[j],X)
    F,Y=data[:2]
    coeff=np.linalg.lstsq(np.column_stack((F,np.ones(len(F)))),Y,rcond=None)[0]
    estimates['fir8']=np.column_stack((X[:,-8:],np.ones(len(X))))@coeff
    record=dict(family=family,group=i,order=best['order'],kind=best['kind'],
        **{k:float(abs(y-v).mean()) for k,v in estimates.items()})
    extra_scores=[]
    if family=='slot':result['challenge'],extra_scores=extra(result['old'],i,data,fn)
    return record,result,extra_scores

def main():
    tasks=[(f,i) for f in CATEGORIES for i in range(32 if f=='slot' else 16)]
    with ProcessPoolExecutor(max_workers=3) as pool:cases=list(pool.map(simulate,tasks))
    scores=[q for q,r,s in cases]
    archive=[dict(family=q['family'],group=q['group'],record=r) for q,r,s in cases]
    rows=[v for q,r,s in cases for v in s]
    csvout('follow_scores',scores);csvout('follow_challenge',rows)
    (P/'follow_catalog.json').write_text(json.dumps(archive,allow_nan=False))
    for fam in CATEGORIES:
        part=[q for q in scores if q['family']==fam]
        print(fam,'orders',np.bincount([q['order'] for q in part],minlength=5).tolist(),
              {k:round(float(np.mean([q[k] for q in part])),5) for k in list(part[0])[4:]})
    rng=np.random.default_rng(131204)
    boot=rng.integers(0,32,(20000,32))
    for p in ('delay','normal','pulse'):
        a=np.array([[q['mae'] for q in rows if q['method']==k and q['probe']==p]
                   for k in ('base','passive','active')])
        print(p,a.mean(1).tolist())
        for i in (0,1):
            d=a[2]-a[i]
            print('active minus',i,d.mean(),np.quantile(d[boot].mean(1),[.0125,.9875]))
if __name__=='__main__':main()

