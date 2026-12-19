"""Current application entry point. All learning happens without simulator access.
Default policy requires evidence of a material improvement over simpler alternatives.
"""
from dataclasses import dataclass
import numpy as np
from cradle12 import Language,Primitive,bind_source
from next.transport import teach,Learned
from baselines import incumbent
import rewrite as rw
import useful,recall

def _check(x,y,n):
    X=np.asarray(x,dtype=float);Y=np.asarray(y,dtype=float)
    if X.shape!=(n,8,3) or Y.shape!=(n,) or not np.isfinite(X).all() or not np.isfinite(Y).all() or abs(X).max()>1.:
        raise ValueError('Expected finite histories in [-1,1] with scalar readings.')
    return X,Y
def learn(examples):
    """Each triple contains a frozen source symbol, 48 changed histories and 48 readings."""
    if len(examples)!=8:raise ValueError('Eight demonstration pairs required.')
    return teach([(op,*_check(x,y,48)) for op,x,y in examples])
def prepare(rule,shuffled,op,x,y,review_x):
    """Return a one-use decision callback. The mismatched rule must have been taught without this target."""
    x,y=_check(x,y,48);review_x,_=_check(review_x,np.zeros(16),16)
    if len(np.unique(np.vstack((x,review_x)).reshape(64,-1),axis=0))!=64:
        raise ValueError('Use disjoint observations.')
    M=rw.matrix(op,x)
    old=incumbent.fit(x,y)
    alternatives=dict(closed=rw.Calibrated(rw.narrow(M,y),op),scratch=rw.Calibrated(rw.compiler(M,x,y,False),op),
                      new_search=rw.Calibrated(teach([(op,x,y)]),op),
                      shuffled=shuffled.calibrate(op,x,y),random=rule.placebo().calibrate(op,x,y))
    return useful.prepare(rule.calibrate(op,x,y),old.full,alternatives,review_x)
def learn_pair(examples):
    ordinary=learn(examples)
    placebo=learn([(examples[(j+3)%8][0],x,y) for j,(_,x,y) in enumerate(examples)])
    return ordinary,placebo
def identify(pairs,pool,observe):
    """Select from anonymous (program, symbol) pairs using eight paid target readings."""
    if np.shape(pool)!=(192,8,3):raise ValueError('A pool of 192 command histories is required.')
    return recall.predict(pairs,pool,observe)

