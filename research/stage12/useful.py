"""A prospective admission policy using review observations only.
This separate engineering follow-up never uses test outcomes to decide.
"""
import numpy as np
from baselines import incumbent

def evaluate(candidate,baseline,alternatives,observed):
    p=np.asarray(candidate,float);b=np.asarray(baseline,float);y=np.asarray(observed,float)
    if not alternatives or any(np.shape(z)!=(16,) or not np.isfinite(z).all() for z in (p,b,y,*alternatives.values())):
        raise ValueError('16 disjoint, complete review values required for every competitor')
    risk=lambda q:float(np.mean(abs(q-y)))
    pool={'incumbent':b,**alternatives}
    k=min(pool,key=lambda s:risk(pool[s]))
    best=risk(pool[k]);err=risk(p);gain=best-err
    good=bool(incumbent.duel(p,b,y) and gain>=.05 and err<=.9*best)
    return good,dict(best=k,best_mae=best,candidate_mae=err,margin=gain)

def prepare(proposal,reference,alternatives,review_x):
    """Freeze all forecasts before unsealing the common 16. A declined edit retains the incumbent."""
    p=proposal(review_x).copy();b=reference(review_x).copy()
    other={k:f(review_x).copy() for k,f in alternatives.items()}
    done=False
    def review(ry):
        nonlocal done
        if done:raise RuntimeError('This review has been consumed.')
        done=True
        ok=incumbent.duel(b,np.zeros(16),ry)
        accept,report=evaluate(p,b if ok else np.zeros(16),other,ry)
        return (proposal if accept else reference if ok else lambda x:np.zeros(len(x))),accept,report
    return review

