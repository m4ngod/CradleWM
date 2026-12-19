"""Independent CradleWM generation and transfer API. No simulator imports."""
import numpy as np
from lexicon import Language, Primitive, qualify, fingerprint
from rewrite import teach, Rewrite, Calibrated
from baselines import incumbent

def bind_source(language,x,y,rx):
    submit=qualify(x,y,rx)
    def decide(ry):
        chosen,old,separate,proposal,report=submit(ry)
        if report['installed']:
            token=language.add(chosen)
            op=language.get(token)
        else:op=old
        return op,report
    return decide
def learn_rewrite(examples):
    """Eight triples (frozen source operation, target fitting histories and labels)."""
    return teach(examples)
def prepare(rule,op,x,y,rx,reference):
    """The reference and the proposed edit must be fixed before review.
    Pass x=None, y=None for strictly uncalibrated calls. Readouts are never persisted into the primitive.
    """
    pending=Calibrated(rule,op) if x is None else rule.calibrate(op,x,y)
    p=pending(rx)
    q=reference(rx)
    done=False
    def review(ry):
        nonlocal done
        if done:raise RuntimeError('Review already opened')
        done=True
        ok=incumbent.duel(q,np.zeros(16),ry)
        use=incumbent.duel(p,q if ok else np.zeros(16),ry)
        if use:return pending,'edit'
        return (reference,'reference') if ok else (lambda X:np.zeros(len(X)),'zero')
    return review

