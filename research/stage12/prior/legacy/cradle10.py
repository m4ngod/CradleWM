"""Minimal deployment interface for the stage-ten unified study.
No simulator, competitor or evaluation labels needed. Pass a bank of candidate
histories, a paid one-index callback and separate blind review callback.
"""
from dataclasses import dataclass
from runtime import np,acquire,legacy,check_prefix,finish,duel
from sites10 import trace
from growth import pick
from integrated import propose
@dataclass
class Response:
    predict:object
    evidence:dict
    def __call__(self,x):return self.predict(np.asarray(x,dtype=float))
    def plan(self,history,position,goal,plans,last=False):
        """Select a three-command block from K two-block proposals, as in control.py."""
        h=np.asarray(history,dtype=float);p=np.asarray(plans,dtype=float)
        assert h.shape==(8,3) and p.ndim==4 and p.shape[1:]==(2,3,3)
        first=np.concatenate([np.broadcast_to(h[3:],(len(p),5,3)),p[:,0]],axis=1)
        err=position+self(first)-goal
        if last:cost=abs(err)
        else:
            second=np.concatenate([first[:,3:],p[:,1]],axis=1)
            cost=.33*abs(err)+abs(err+self(second))
        i=int(cost.argmin())
        return i,p[i,0].copy()

def fit(pool,measure,review_x,review):
    pool,rx=[np.array(x,dtype=float,copy=True) for x in [pool,review_x]]
    if pool.shape!=(192,8,3) or rx.shape!=(16,8,3):raise ValueError('Expected 192 candidates and 16 review histories')
    if not np.isfinite(pool).all() or not np.isfinite(rx).all():raise ValueError('Nonfinite input')
    ids,y=acquire(pool,measure,48)
    trigger,key,err=check_prefix(pool,ids,y)
    old,extra=legacy(pool,ids,y)
    evidence=dict(ids=ids,alarm=trigger,diagnostic=key,rmse=err,installed='legacy',review=16)
    if trigger:
        x=pool[ids]
        c=trace(x)
        curve=pick(c,y)['grow']
        options,_,losses=propose(x,y)
        route=min(losses,key=losses.get)
        candidate=options[route]
        pc=curve(rx);pr=candidate(rx)
        evidence.update(proposed=route,site=c.info[curve.site],risk=losses)
    f,held=finish(old,extra,rx,review)
    if trigger:
        if duel(pc,f(rx),held):
            f=curve;evidence['installed']='local_curve'
        if duel(pr,f(rx),held):
            f=candidate;evidence['installed']=route
    return Response(f,evidence)
