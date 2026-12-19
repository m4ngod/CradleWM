"""Trace affine paths above a replaceable node. No labels used here.
A site computes sum_t w(x,t)*F(z(x,t)). F is not part of the frozen tree.
For an additive branch the unchanged sibling is dropped (a distinct hypothesis).
"""
from runtime import np,memory9,evaluate,formula,lru_cache
from dataclasses import dataclass
def relabel(t,p):
    if isinstance(t,str):return 'x'+str(p[int(t[1])])
    if t[0]=='read':return (t[0],t[1],relabel(t[2],p))
    return (t[0],*[relabel(q,p) for q in t[1:]])
@lru_cache(None)
def legacy_trees():
    return tuple(relabel(op.program.trees[0],op.order) for op in memory9())
def S(z):
    # Compress scalar readouts into the same eight-slot layout.
    if z.ndim==1:return np.broadcast_to(z[:,None],(len(z),8))
    return z
def all_sites(x):
    memo={}
    out=[]
    def val(t):return evaluate(t,x,memo)
    mean=np.full((len(x),8),1./8)
    def insert(label,z,w,family):
        out.append((label,S(z),w,family))
    def walk(t,w,prefix):
        insert(prefix+'('+formula(t)+')',val(t),w,'internal')
        if isinstance(t,str):return
        op=t[0]
        if op=='mul':
            walk(t[1],w*val(t[2]),prefix+'L')
            walk(t[2],w*val(t[1]),prefix+'R')
        elif op in ('add','sub'):
            walk(t[1],w,prefix+'L')
            walk(t[2],w if op=='add' else -w,prefix+'R')
        elif op=='delta':
            v=w.copy();v[:,0]=0
            v[:,:-1]-=w[:,1:]
            walk(t[1],v,prefix+'D')
        elif op=='acc':walk(t[1],w[:,::-1].cumsum(1)[:,::-1],prefix+'C')
        elif op=='avg':walk(t[1],w.sum(1,keepdims=True)*mean,prefix+'A')
        else:
            # Replacing a nonlinear segment bypasses the old nonlinearity.
            walk(t[1],w,prefix+'B')
    for i,t in enumerate(legacy_trees()):
        tag='p%d:'%i
        insert(tag+formula(t),val(t),mean,'readout')
        assert t[1] in (0,1)
        w=mean if t[1]==0 else np.broadcast_to(np.eye(8)[-1],mean.shape)
        walk(t[2],w,tag)
    streams=['x0','x1','x2']
    seeds=[*streams]
    for i,a in enumerate(streams):
        for b in streams[i+1:]:
            seeds.extend([(op,a,b) for op in ('add','sub','mul')])
    for a in seeds:
        for t in (a,('delta',a),('acc',a)):
            z=val(t)
            insert('mean@'+formula(t),z,mean,'local')
            if isinstance(a,str):
                insert('end@'+formula(t),z,np.broadcast_to(np.eye(8)[-1],mean.shape),'local')
                for b in streams:
                    if a!=b:insert('weight@'+formula(t)+'*'+b,z,mean*val(b),'local')
    return out

@lru_cache(None)
def canonical():
    # Detect equivalent first-moment and higher-moment responses on independent
    # synthetic input probes. Retain one representative of each linear functional.
    x=np.random.default_rng(75109).uniform(-1.,1.,(24,8,3))
    seen=set();ix=[]
    for j,(label,z,w,kind) in enumerate(all_sites(x)):
        v=np.concatenate([(w*z**i).sum(1) for i in (0,1,2,3)])
        if np.linalg.norm(v)<1.e-7:continue
        v=v/np.linalg.norm(v)
        key=tuple(np.rint(1e7*v*np.sign(v[np.argmax(abs(v))])).astype(int))
        if key in seen:continue
        seen.add(key);ix.append(j)
    return tuple(ix)
@dataclass
class Context:
    z:np.ndarray
    w:np.ndarray
    info:list
    def __len__(self):return len(self.info)
    def take(self,ids):
        return Context(self.z[:,ids],self.w[:,ids],self.info)
def trace(x):
    r=all_sites(x)
    L=[r[j] for j in canonical()]
    return Context(np.stack([a[1] for a in L]),np.stack([a[2] for a in L]),[(a[0],a[3]) for a in L])
if __name__=='__main__':
    X=np.random.default_rng(2).uniform(-1,1,(48,8,3))
    t=trace(X);print(len(t),t.info[:12])
