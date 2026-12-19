"""Unified experimental CradleWM, stage 8. No benchmark or simulator imports.

propose receives an unlabelled command bank, a one-index sensor callback and optionally
the axis retained by a previously accepted proposal. Challenge labels are never fit.
"""
import numpy as np
from dataclasses import dataclass
from learner import acquire,fit,alarm,axes,SD
from state import fit_state
from readout import regression
from competition import decide

def extrema(X):
    # Generic temporal maxima, lag similarities and spectral magnitudes.
    Z=X@axes(60).T
    z=[Z.max(1),-Z.min(1),abs(Z).max(1),np.ptp(Z,axis=1)]
    U=X/np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1.e-6)
    for k in (1,2,3):
        cos=(U[:,k:]*U[:,:-k]).sum(2)
        z.extend([cos.max(1,keepdims=True),-cos.min(1,keepdims=True)])
    A=np.arange(X.shape[1])
    for f in (1.,1.5,2.,2.5,3.,3.5):
        R=np.stack([np.sin(2*np.pi*f*A/8),np.cos(2*np.pi*f*A/8)],axis=1)
        z.append(np.linalg.norm(np.linalg.qr(R-R.mean(0))[0].T@Z,axis=1))
    return np.column_stack(z)

def piecewise(pool,ix,y):
    # Search sparse one-sided responses. Thresholds use only unlabelled pool geometry.
    V=extrema(pool); X=V[ix]
    cuts=np.quantile(V,[.60,.74,.82,.88,.93,.96,.98],axis=0)
    F=np.maximum(X[:,None,:]-cuts[None],0.)
    F=np.concatenate([F,np.sqrt(F)],axis=1)
    norm=(F*F).sum(0)
    proj=(F*y[:,None,None]).sum(0)
    score=proj**2/np.maximum(1.e-9,norm)
    i,j=np.unravel_index(np.argmax(score),score.shape)
    threshold=cuts[i%len(cuts),j]
    gain=proj[i,j]/max(norm[i,j],1.e-9)
    def predict(A):
        a=np.maximum(0.,extrema(A)[:,j]-threshold)
        return gain*(np.sqrt(a) if i>=len(cuts) else a)
    return predict

def zero(X):return np.zeros(len(X))
@dataclass
class Outcome:
    predict:object
    memory:object
    kind:str
    matched:bool

@dataclass
class Proposal:
    ids:list
    q:np.ndarray
    matched:bool
    candidates:dict
    def resolve(self,review_x,read,mode='full'):
        # Freeze every forecast before observing the 16 new contrasts.
        eligible={k:f for k,f in self.candidates.items() if not
                  (mode=='direct' and k!='direct' or mode=='no_local' and k=='local')}
        preds={k:f(review_x) for k,f in eligible.items()}
        y=np.asarray(read())
        assert y.shape==(16,)
        b=np.zeros(len(y)); best='keep'; fn=zero
        for k,p in preds.items():
            improve=abs(y-b)-abs(y-p)
            if decide(p,b,y).accept and (mode=='v1' or improve.sum()-improve.max()>0):
                b=p;best=k;fn=eligible[k]
        return Outcome(fn,self.q.copy() if best in ('direct','state') else None,best,self.matched)

def build(pool,ix,y,m,prior=None):
    X=pool[ix];q=m.q[0]
    matched=prior is not None and abs(q@prior)>=.86
    if matched:q=prior
    candidates={}
    if alarm(y):
        candidates['direct']=regression(X,y,q)
        candidates['state']=fit_state(X,y,q)
        # Local proposal if a minority of observations accounts for most energy.
        if np.sort(y*y)[-max(1,len(y)//3):].sum()>.88*(y@y):
            candidates['local']=piecewise(pool,ix,y)
    return Proposal(ix,q,matched,candidates)

def propose(pool,measure,budget=48,prior=None,policy='active'):
    assert pool.shape==(192,8,3) and 16<=budget<=192
    ix,y=acquire(pool,measure,budget,policy)
    m=fit(pool[ix],y)
    return build(pool,ix,y,m,prior)

