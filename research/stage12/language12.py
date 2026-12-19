"""Stage 12 current API. A callable scalar symbol and a reusable operation over symbols."""
from dataclasses import replace
import json
import numpy as np
from controller12 import Language,Primitive,bind_source,identify,_check
from order.model import fit,load,Rank
from lexicon import fingerprint
from baselines import incumbent
import rewrite as rw
import useful

def learn_pair(examples):
    if len(examples)!=8:raise ValueError('Expected eight calibration/response pairs')
    batch=[(op,*_check(x,y,48)) for op,x,y in examples]
    winner,_,_,trace=fit(batch)
    challenge=fit([(batch[(i+3)%8][0],x,y) for i,(_,x,y) in enumerate(batch)])[0]
    return winner,challenge,trace

def prepare(rule,shuffled,op,x,y,review_x):
    x,y=_check(x,y,48)
    review_x,_=_check(review_x,np.zeros(16),16)
    if len(np.unique(np.vstack([x,review_x]).reshape(64,-1),axis=0))!=64:
        raise ValueError('Separate fitting and review observations required.')
    M=rw.matrix(op,x)
    changed=replace(rule,frame=np.roll(rule.frame,1,axis=1).tolist()) if isinstance(rule,Rank) else rule.placebo()
    alternatives=dict(closed=rw.Calibrated(rw.narrow(M,y),op),
                      scratch=rw.Calibrated(rw.compiler(M,x,y,False),op),
                      new_search=rw.Calibrated(fit([(op,x,y)])[0],op),
                      shuffled=shuffled.calibrate(op,x,y),random=changed.calibrate(op,x,y))
    return useful.prepare(rule.calibrate(op,x,y),incumbent.fit(x,y).full,alternatives,review_x)

class RuleBook:
    """A provisional candidate cannot be retrieved as a reusable rule.
    Review outcomes refer to independent, distinct component calibrations.
    As in the experiment, teachers are disjoint from these validation components.
    """
    def __init__(self,records=()):
        self._rules={}
        for r in records:
            key=self.admit(load(r['rule']),r['evidence'])
            if not key or key!=r['id']:raise ValueError('Invalid record')
    def admit(self,rule,evidence):
        if len(evidence)!=3 or len({key for key,ok in evidence})!=3:
            raise ValueError('Require exactly three distinct validation components')
        if any(type(ok) is not bool or not isinstance(key,str) or not key for key,ok in evidence):
            raise ValueError('Require component addresses and Boolean decisions')
        if sum(ok for key,ok in evidence)<2:return None
        body=rule.export()
        key=fingerprint(body)
        self._rules.setdefault(key,json.dumps(dict(id=key,rule=body,evidence=evidence),allow_nan=False))
        return key
    def export(self):return [json.loads(v) for v in self._rules.values()]
    def get(self,key):
        obj=json.loads(self._rules[key])
        if fingerprint(obj['rule'])!=key:raise ValueError('Mutated program')
        return load(obj['rule'])
    def validate(self,rule,shuffled,batch):
        """Each tuple is (op, fit_x, fit_y, new_x, new_y). No test labels."""
        if len(batch)!=3:raise ValueError('Expected three separate validation components')
        evidence=[]
        for op,x,y,rx,ry in batch:
            _,ok,_=prepare(rule,shuffled,op,x,y,rx)(ry)
            evidence.append((op.id,bool(ok)))
        return self.admit(rule,evidence)

