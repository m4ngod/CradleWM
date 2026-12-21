"""Exploratory cold-control sensitivity: enable Stage 17 stateless expressions in all folds.

The frozen three-trace menu took the intersection of available fold families, so
unlike larger budgets its cold model did not use newly trained stateless trees.
No primary learner or measurement is changed. This control never writes memory.
"""
from score18 import *
from agent17 import SPECS

def fit_extra(case):
    candidates=list(case.new)
    # Mirror the Stage 17 stateless search on each fold, including its specifications.
    bins={}
    for idx,_ in case.folds:
        u,y=case.u[idx],case.y[idx]
        for j,(p,r,d) in enumerate(SPECS):
            t=batch(u,y,case.sensor,p)
            m=train(t,p,r,d,case.sensor)
            bins.setdefault(('basic',j),[]).append(Box(m))
            if j in (2,4):
                ex=generate(t[0][:,:5],t[2],residual(m,t))
                for k in (1,4):
                    b=train(t,p,r,d,case.sensor,ex[:k])
                    bins.setdefault(('expression',j*10+k),[]).append(Box(b))
    for (action,num),models in bins.items():
        candidates.append(case.cv(models,action,(),.012+(.003 if action=='expression' else 0)))
    return best(candidates)

def work(args):
    root,pol,c,g=args
    folder=root/pol/(c+str(g))
    choices=[]
    with np.load(folder/'obs.npz') as z:
        for k in range(2,11):
            r,u,y=[z[str(k)+s] for s in 'ruy']
            assert len(u)==3
            choices.append(fit_extra(Case(r,u,y)))
    rows=[];env=sequence(c,g)
    for k,q in enumerate(choices,2):
        target=order(c,g)[k]
        d=dict(policy=pol,stream=c+str(g),visit=k,role=ROLES[target],family=q.action)
        for h in [8,32]:
            t=tests(c,g,k,h)
            d['expanded'+str(h)]=deviation(q.m.rollout(t)[:,-1],env[target](t))
        rows.append(d)
    return rows
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
    assert seal(base)==json.loads((out/'inputs.json').read_text())['predictions']
    todo=[j for j in jobs(base) if j[1] in ('few','unpaired')]
    with ProcessPoolExecutor(max_workers=9) as pool:
        rows=list(chain.from_iterable(pool.map(work,todo)))
    write(out/'sensitivity.csv',rows)
    for pol in ['few','unpaired']:
        s=[r for r in rows if r['policy']==pol]
        print(pol,len(s),sum(z['family']=='expression' for z in s),*[np.mean([x['expanded'+str(k)] for x in s]) for k in [8,32]])

