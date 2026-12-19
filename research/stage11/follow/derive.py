"""A learned rule f(s) -> f(C[s]). C and its argument position come from a deployed graph."""
import invent as V
import numpy as np

def paths(t):
    if isinstance(t,int):return
    for i,c in enumerate(t[1:],1):
        if isinstance(c,int):continue
        yield (i,),c
        for s,r in paths(c):yield (i,)+s,r

def fill(t,path,value):
    if not path:return value
    a=list(t);i=path[0];a[i]=fill(a[i],path[1:],value)
    return tuple(a)
def propose(rule,x,y):
    """Select a nontrivial context by measuring the effect of bypassing it on source fit.
    The base subtree is removed and its consumer becomes a new operation on other streams.
    """
    memo={}
    base=rule.predict(x)
    def q(t,h):return V.heads(V.compute(t,x,memo)[None])[0,h]
    cand=[]
    for i,(t,h,w) in enumerate(zip(rule.body,rule.heads,rule.beta)):
        for path,inner in paths(t):
            z=w*(q(inner,h)-q(t,h))
            z-=z.mean() # recalibrate constant
            delta=float(np.mean((base+z-y)**2)-np.mean((base-y)**2))
            cand.append((delta,i,path,t,inner))
    if not cand:return
    loss,i,path,t,inner=max(cand,key=lambda d:d[0])
    if loss<=0:return
    return dict(tree=t,port=path,inside=inner,body=render(t,path),
                bypass=loss,fork=V.signature(t),index=i)
def render(t,path):
    if not path:return '$'
    return t[0]+'('+','.join(render(c,path[1:]) if j==path[0] else V.show(c)
                              for j,c in enumerate(t[1:],1))+')'
def children(t):
    if isinstance(t,int):return
    yield t
    for c in t[1:]:yield from children(c)
def install(lib,draft,x,y,arm):
    # Frozen source body vs learned open context. No source label or source target data.
    perms=list(V.permutations(range(3)))
    terms=[]
    path=lib['port']
    for perm in perms:
        t=V.rebind(lib['tree'],perm)
        if arm=='closed':
            terms.append(t)
            continue
        # Each candidate must plug in a computed stream from the new object's own draft.
        args=list(dict.fromkeys(r for body in draft.body for r in children(body)))
        if not args:args=list(range(3))
        if arm=='random':
            # Same arity, number of sites in each candidate, structure and depth.
            # Rewire the final terminal of every plug-in, holding the caller fixed.
            args=[V.perturb(r) for r in args]
        for arg in args:terms.append(fill(t,path,arg))
    memo={};features=V.heads(np.stack([V.compute(t,x,memo) for t in terms]))
    out=V.select([(t,h) for t in terms for h in range(8)],features.reshape(-1,len(y)),y,[len(terms)])
    return out

