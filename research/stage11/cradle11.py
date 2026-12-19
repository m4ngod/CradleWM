"""Standalone inference entry point for the stage 11 research controller.
No simulator or HOUDINI import. The comparison code is unchanged by this wrapper.
"""
from dataclasses import dataclass
from copy import deepcopy
import numpy as np
import incumbent
import invent
from follow import derive

def _check(x,n):
    v=np.array(x,dtype=float,copy=True)
    if v.shape!=(n,8,3) or not np.isfinite(v).all() or abs(v).max()>1.:
        raise ValueError('Expected finite histories in [-1,1] with 8 steps and 3 channels.')
    return v
def _labels(y,n):
    a=np.array(y,dtype=float,copy=True)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('Invalid observations.')
    return a
def _zero(x):return np.zeros(len(x))
@dataclass(frozen=True)
class Forecast:
    predict:object
    decision:str
    edit:object
    evidence:dict

def prepare(x,y,review_x,*,mode='auto',edit=None):
    """Return a one-use decision function. Supply the review readings only afterwards.

    'auto' is the selector tested in 11-B, 'screened' the 11-A arm, 'open'
    bypasses nomination and can export a context, 'induced' consumes it on a
    paired target. These are different experimental arms. The default does
    not silently add a transfer stage.
    """
    x=_check(x,48);y=_labels(y,48);rx=_check(review_x,16)
    if len(np.unique(np.concatenate((x,rx)).reshape(64,-1),axis=0))!=64:
        raise ValueError('Use distinct fitting and review histories.')
    if mode not in ('screened','auto','open','induced'):raise ValueError(mode)
    if mode!='induced' and edit is not None:raise ValueError('Use induced for a source edit.')
    previous=incumbent.fit(x,y)
    rule,info=invent.train(x,y,previous)
    tag='graph';fn=rule.predict;chosen=rule
    if mode=='screened' and not info['propose']:
        tag='retained';fn=previous.full;chosen=None
    elif mode=='auto':
        s=invent.search(x[:36],y[:36],True)
        e=invent.error(s.predict,x[36:],y[36:])
        info['serial_error']=e
        if info['forecast_error']>=e:
            tag='serial';chosen=invent.search(x,y,True);fn=chosen.predict
    elif mode=='induced' and edit is not None:
        ed=deepcopy(edit);ed['tree']=invent.load_tree(ed['tree'])
        chosen=derive.install(ed,rule,x,y,'induced')
        tag='induced';fn=chosen.predict
    b=previous.full(rx).copy();p=fn(rx).copy()
    used=False
    def decide(ry):
        nonlocal used
        if used:raise RuntimeError('Review already consumed')
        ry=_labels(ry,16);used=True
        accepted=incumbent.duel(b,np.zeros(16),ry)
        win=incumbent.duel(p,b if accepted else np.zeros(16),ry)
        deployed=fn if win else previous.full if accepted else _zero
        recipe=derive.propose(rule,x,y) if win and mode=='open' else None
        log=dict(gate=info,mode=mode,proposal=tag,prior_accepted=accepted,won=win,
                 program=chosen.export() if chosen else None)
        return Forecast(deployed,tag if win else 'previous' if accepted else 'zero',recipe,log)
    return decide

