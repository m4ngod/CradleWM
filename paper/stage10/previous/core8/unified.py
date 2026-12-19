"""Convenience wrapper for the final dimensionality follow-up.

For the originally blinded model, call cradle8.propose directly. This wrapper adds
only the same support-only candidate as the adaptive branch of dimension.py.
"""
import numpy as np
from cradle8 import propose
from expand import fit_dimension

def propose_expanded(pool,measure,budget=48,prior=None):
    log={}
    def observe(i):
        assert i not in log
        log[i]=float(measure(i))
        return log[i]
    draft=propose(pool,observe,budget,prior)
    rank=None
    if draft.candidates:
        X=pool[draft.ids]
        rank,_,models=fit_dimension(X,np.array([log[k] for k in draft.ids]))
        draft.candidates['extra']=models[rank-1]
    return draft,rank

