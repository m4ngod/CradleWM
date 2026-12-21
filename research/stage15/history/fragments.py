"""Training-only fragment proposals for one already accepted source expression."""
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import sys
import numpy as np

S14 = Path(__file__).resolve().parents[2] / 'stage14'
sys.path.insert(0, str(S14))
from cwm14 import (POINT, TEMP, GATES, CROSS, paths, columns, depth, Formula,
                   fit_pool, regress, incumbent, zero)

ORDERS = tuple(permutations(range(3)))
BLIND = {op: names[(i+1) % len(names)] for names in (POINT+TEMP, CROSS+GATES)
         for i,op in enumerate(names)}


def bind(e, perm, blind=False):
    if e[0]=='x':
        return ('x', perm[e[1]])
    op = BLIND[e[0]] if blind else e[0]
    return (op, *(bind(child, perm, blind) for child in e[1:]))


def subtrees(e):
    yield e
    if e[0] != 'x':
        for child in e[1:]:
            yield from subtrees(child)


def dictionary(source, blind=False):
    # Each occurrence is immutable. Only its argument binding and readout vary.
    return tuple(dict.fromkeys((mode,bind(e,perm,blind))
                for _,root in source for e in subtrees(root)
                for perm in ORDERS for mode in ('end','mean')))


@dataclass
class Candidate:
    score: float
    predictor: Formula
    count: int
    deep: int
    @property
    def keys(self):
        return self.predictor.keys


def select(x, y, candidates, count):
    def risk(formula):
        e = formula(x[36:])-y[36:]
        return float(np.mean(e*e)+.012*len(formula.keys)
                     +.015*sum(depth(expr) for _,expr in formula.keys))
    chosen = min(candidates, key=risk)
    z = columns(x, chosen.keys)
    return Candidate(risk(chosen),regress(z,y,chosen.keys),count,
                     sum(depth(e)>=2 for _,e in chosen.keys))


def parts(x,y,source,blind=False):
    terms = dictionary(source,blind)
    formulas = paths(columns(x[:36], terms), y[:36], terms)
    return select(x, y, formulas, len(terms))


def whole(x,y,source,all_permutations):
    orders = ORDERS if all_permutations else ORDERS[:1]
    def options():
        for p in orders:
            keys = tuple((m,bind(e,p)) for m,e in source)
            yield regress(columns(x[:36],keys),y[:36],keys)
    return select(x,y,options(),len(orders))


def prepare(x, y, rx, source, alternatives):
    old = incumbent.fit(x,y).full
    candidates = {
        "cold": select(x,y,(f for _,f in fit_pool(x[:36],y[:36])),0),
        "whole": whole(x,y,source,False),
        "permuted": whole(x,y,source,True),
        "parts": parts(x,y,source),
        "blind": parts(x,y,source,True)
    }
    assert candidates["parts"].count == candidates["blind"].count
    for k,other in enumerate(alternatives):
        candidates["other"+str(k)] = parts(x,y,other)
    original = old(rx).copy()
    pending = {k:c.predictor(rx).copy() for k,c in candidates.items()}
    selected = {k:c.score < candidates["cold"].score for k,c in candidates.items()}
    used = False

    def finish(ry):
        nonlocal used
        if used:
            raise RuntimeError("Review already consumed")
        used = True
        allow = bool(incumbent.duel(original,np.zeros(16),ry))
        base = old if allow else zero
        value = original if allow else np.zeros(16)
        passes = {k:bool(incumbent.duel(v,value,ry)) for k,v in pending.items()}
        return allow,base,candidates,selected,passes
    return finish
