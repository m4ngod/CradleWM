"""Post hoc equal-size four-parameter control and independent score checks.
Four sign patterns change the orientation of the nonlinear action features of each
proposed two-source bridge. Keep the first two (linear) coordinates, norms,
latent rank, reset, receiver, validation folds, regularization, candidate count,
and every fallback fixed. The same perturbation is used across all sources. Do
not select a pattern by accuracy. Each alternative is a separate competition.
"""
from replicate import *
from learner20 import interface, phi
from statistics import mean
from collections import defaultdict
MASKS=np.ones((4,9))
MASKS[:,2:]=sd(218901).choice([-1.,1.],(4,7))
assert len(np.unique(MASKS,axis=0))==4 and (MASKS.min(axis=1)<0).all()

def controls(learner,r,u,y):
    x=lag(phi(u),8).reshape(-1,8,9)
    zero=r.mean(0)
    folds=[(np.arange(3)!=k,np.arange(3)==k) for k in range(3)]
    rest=[v for v in learner.pairs if v.name!='bridge']
    orig=[v for v in learner.pairs if v.name=='bridge']
    out=[]
    for mask in MASKS:
        alt=[]
        for q in orig:
            f=q.model.f*mask[:,None]
            m,e=interface(x,y-zero,zero,f,q.model.h,folds)
            alt.append(Choice('bridge',q.src,m,e))
        assert len(alt+rest)==len(learner.pairs)
        out.append(choose(learner.single,alt+rest))
    return out

def one(job):
    c,g,rep=job
    sid=c+str(g)
    q=['three','replica'][rep]
    old_panel=c in 'efgh'
    stream=curriculum(c,g) if old_panel else design(c,g)
    base=ROOT/'evidence' if old_panel else D/'simulations/heldout'
    # Logs in the new run are optional for reproducing this diagnostic.
    f=base/q/sid/'log.jsonl'
    logs=[json.loads(v) for v in f.read_text('utf8').splitlines()] if f.exists() else None
    model=CradleWM()
    kept=[]
    for k,(name,dev) in enumerate(stream):
        r,u,y=measure(dev,[200538 if old_panel else 216871,ord(c),g,k,rep],12 if k<4 else 3)
        slots={row['id'] for row in model.legacy.rows}
        chosen=model.learn(r,u,y)
        if logs:
            assert digest([r,u,y])==logs[k]['obs']
            assert encode([v.meta() for v in model.single+model.pairs])==encode(logs[k]['menu'])
            assert encode(chosen.meta())==encode(logs[k]['chosen'])
        if k>=4:
            alt=controls(model,r,u,y)
            arms=dict(cwm=chosen,**model.ctrl,**extra(model,slots))
            arms.update({'scramble'+str(j):v for j,v in enumerate(alt)})
            kept.append((k,arms))
    rows=[]
    for k,arms in kept:
        role,dev=stream[k]
        row=dict(condition=q,panel=c,stream=sid,visit=k,role=role,mix=int(role in ('ab','cd')))
        for h in [8,32]:
            t=(probes if old_panel else test_actions)(c,g,k,rep,h)
            gold=dev(t)
            pred={}
            for key,ch in arms.items():
                if h==32 and key not in ['cwm','single','rewire']:continue
                if id(ch.model) not in pred:
                    pred[id(ch.model)]=mae(ch.rollout(t)[:,-1],gold)
                row[key+str(h)]=pred[id(ch.model)]
        row['perturbed8']=mean(row['scramble'+str(i)+'8'] for i in range(4))
        rows.append(row)
    return rows
def run():
    check()
    old=read(ROOT/'results/main/scores.csv')
    new=read(D/'results/new_scores.csv')
    ref={(r['condition'],r['stream'],int(r['visit'])):r for r in old+new if r['condition']!='six'}
    jobs=[(c,g,rep) for c in 'efghijk' for g in range(8 if c in 'efgh' else 16) for rep in range(2)]
    with ProcessPoolExecutor(10) as p:
        rows=[r for b in p.map(one,jobs) for r in b]
    assert len(rows)==len(ref)==800
    for r in rows:
        rr=ref[r['condition'],r['stream'],r['visit']]
        assert rr['role']==r['role']
        for key in ['cwm8','single8','rewire8','stage198','cwm32','single32','rewire32']:
            assert abs(float(rr[key])-r[key])<1e-10
    print(MASKS)
    write(D/'results/matched.csv',rows)
    totals=[]
    for grp in ['efgh','e','fgh','ijk','ij','i','j','k']:
        for mix in (1,0):
            sel=[r for r in rows if r['panel'] in grp and r['mix']==mix]
            summ={k:mean(r[k] for r in sel) for k in ['stage198','legacy8','single8','paironly8','rewire8','cwm8','perturbed8','slotsingle8','slotfull8','scramble08','scramble18','scramble28','scramble38']}
            totals.append(dict(families=grp,mixed=mix,n=len(sel),**summ))
    write(D/'results/matched_summary.csv',totals)
    print((D/'results/matched_summary.csv').read_text('utf8'))
if __name__=='__main__':run()
