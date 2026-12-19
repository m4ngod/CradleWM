"""CradleWM stage 9. No simulation dependency. Version 8 is the initial model class."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'core8'))
from cradle8 import build,zero
from learner import fit, acquire, SD
from expand import fit_dimension
from competition import decide
from synthesis import discover,formula,LearnedPool,refit

def old(pool,ids,y):
    X=pool[ids]
    m=fit(X,y)
    draft=build(pool,ids,y,m)
    if draft.candidates:
        rank,_,models=fit_dimension(X,y)
        draft.candidates['extra']=models[rank-1]
    return draft
def diagnose(pool,ids,y):
    # Last quarter of the paid history diagnoses the *initial* hypothesis family.
    split=len(y)-max(6,len(y)//4)
    prev=old(pool,ids[:split],y[:split])
    cand={'keep':zero,**prev.candidates}
    errors={key:np.mean((fn(pool[ids[split:]])-y[split:])**2) for key,fn in cand.items()}
    key=min(errors,key=errors.get)
    trigger=bool(errors[key]>max((1.75*SD)**2,.0225*np.mean(y[split:]**2)))
    return trigger,key,y-cand[key](pool[ids]),float(np.sqrt(errors[key]))
def duel(p,b,y):
    gains=abs(y-b)-abs(y-p)
    return bool(decide(p,b,y).accept and gains.sum()-gains.max()>0)

def submit(initial,extras,review_x,read):
    base={k:f(review_x) for k,f in initial.items()}
    proposals={k:f(review_x) for k,f in extras.items()}
    y=read()
    assert y.shape==(16,)
    b=np.zeros(16);accepted=zero;key='keep'
    for k,p in base.items():
        if duel(p,b,y):
            accepted=initial[k];key=k;b=p
    chosen={'v8':(accepted,False)}
    for k,p in proposals.items():
        approved=duel(p,b,y)
        chosen[k]=(extras[k] if approved else accepted,approved)
    return chosen,key

def trees_of(m):
    if isinstance(m,LearnedPool):
        return [('read',i,m.tree) for i in (0,1,2,3,5)]
    return m.trees
def describe(m):
    if m is None:return None
    return dict(type='time' if isinstance(m,LearnedPool) else 'formula',
                formula=[formula(t) for t in trees_of(m)],parts=m.export())

def run(pool,measure,review_x,read,budget=48,experiment=False,memory=None,policy='active'):
    ids,y=acquire(pool,measure,budget,policy)
    initial=old(pool,ids,y)
    X=pool[ids]
    need,key,res,check=diagnose(pool,ids,y)
    extras={};steps=[];candidate=None
    if need or experiment:
        candidate,D=discover(X,y,res,initial.q)
        steps=D.counts
        if need:extras['grow']=candidate
        if experiment:extras['force']=candidate
    if experiment:
        import nonlinear
        strong=nonlinear.fit(X,y)
        extras['kernel']=strong
        if need:
            for name,guide,n in [('shallow','real',1),('scramble','shuffle',4),('direct','none',4)]:
                challenger,d=discover(X,y,res,initial.q,guide,n)
                assert d.counts==steps[:len(d.counts)]
                extras[name]=challenger
    if memory is not None:
        # Store an executable subprogram, never the old input/label pairs.
        extras['memory']=refit(trees_of(memory),X,y)
    chosen,inc=submit(initial.candidates,extras,review_x,read)
    for k in (('grow','scramble','shallow','direct') if experiment else ('grow',)):
        chosen.setdefault(k,chosen['v8'])
    if experiment:
        chosen['kernel_only']=(strong,False)
        chosen['raw']=(candidate,False)
    return chosen,dict(alarm=int(need),diagnostic=key,residual_rms=check,incumbent=inc,ids=ids,counts=steps,
                       program=describe(candidate) if need else None),candidate if chosen['grow'][1] else None

