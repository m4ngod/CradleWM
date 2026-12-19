"""Directed adaptation to new draws of previously disclosed continuous mechanisms."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import json
from dataclasses import replace
from . import search,controls

def stable(a):
    roots=np.roots(np.r_[1.,-a])
    return max(abs(roots))<.98

def states(X,a):
    n=len(a)
    s=np.zeros((len(X),n))
    for x in X.T:
        first=x+s@a
        s[:,1:]=s[:,:-1].copy()
        s[:,0]=first
    return np.column_stack((s,np.ones(len(s))))

def synth(X,y,order):
    # Recover an initial sequence of impulse weights from terminal labels.
    h=np.linalg.lstsq(np.column_stack((X[:,::-1],np.ones(len(X)))),y,rcond=None)[0][:-1]
    M=np.array([h[j-order:j][::-1] for j in range(order,len(h))])
    a=np.linalg.lstsq(M,h[order:],rcond=None)[0]
    while not stable(a):a*=.75
    def risk(v):
        if not stable(v):return 1.e12
        A=states(X,v);w=np.linalg.lstsq(A,y,rcond=None)[0]
        return np.mean((y-A@w)**2)
    for d in 2.**-np.arange(2,11):
        for _ in range(2):
            for direction in np.eye(order):
                a=min((a,a+d*direction,a-d*direction),key=risk)
    c=np.linalg.lstsq(states(X,a),y,rcond=None)[0]
    return dict(kind='linear',order=order,feedback=a.tolist(),readout=c.tolist())

def predict(obj,X):
    if obj['kind']=='linear':
        return states(X,np.array(obj['feedback']))@np.array(obj['readout'])
    if obj['kind']=='tree':return search.Program(**obj['tree']).predict(X)
    return search.instant(obj['static'],X)

def choose(X,y,V,dy):
    first=search.fit(X,y,V,dy)
    pool=[dict(kind='static',order=0,static=first['plain'])]
    pool.extend(synth(X,y,d) for d in range(1,5))
    tree=dict(kind='tree',order=1,tree=first['program'])
    if first['memory']:pool.append(tree)
    # Parsimony under paired validation noise. Preserve the materiality test
    # against zero memory. The lowest-complexity eligible rule wins.
    err=np.array([abs(predict(o,V)-dy) for o in pool])
    risk=err.mean(1);winner=risk.argmin()
    se=(err-err[winner]).std(axis=1)/np.sqrt(len(V))
    good=[i for i,o in enumerate(pool) if risk[i]<=risk[winner]+se[i]+1.e-12 and
        risk[i]+.05<=risk[0] and risk[i]<=.9*risk[0]]
    k=min(good,key=lambda j:(pool[j]['order'],risk[j])) if good else 0
    return dict(selected=k,pool=pool,validation=risk.tolist(),old=first)

def options(old,X,y):
    # Generic simplification. Delete one numeric term, independently for
    # every role including the input and the previous register.
    if not old['memory']:return []
    obj=search.Program(**old['program'])
    base=np.mean((obj.predict(X)-y)**2)
    variants=[obj]
    for j,b in enumerate(obj.bias):
        if b==0:continue
        delta=obj.bias.copy();delta[j]=0.
        alt=replace(obj,bias=delta)
        if np.mean((alt.predict(X)-y)**2)<=base+.015:variants.append(alt)
    return variants

def challenge(models,X,active):
    Y=np.array([p.predict(X) for p in models])
    if active:return np.argsort(-np.var(Y,axis=0),kind='stable')[:16]
    return np.arange(16)

def reconsider(models,X,y):
    scores=[np.mean((p.predict(X)-y)**2) for p in models]
    return int(np.argmin(scores))

