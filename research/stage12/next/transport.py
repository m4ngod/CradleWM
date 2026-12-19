"""Induce a new operation on an operator-valued argument and a stream.
Only the device measurements and teaching pairs enter this file.
"""
from dataclasses import dataclass,asdict
from itertools import permutations,product
import numpy as np
import rewrite as rw
from lexicon import grid_response

def initial():
    # A coordinate frame may use either polarity and any ordered pair, or mix all channels.
    v=[np.eye(3)[[i,j]]*np.array([u,w])[:,None] for i,j in permutations(range(3),2) for u,w in product([-1.,1.],repeat=2)]
    rng=np.random.default_rng(120109)
    for _ in range(40):
        a=rng.normal(size=(2,3))
        v.append(a/np.linalg.norm(a,axis=1,keepdims=True))
    return np.stack(v)
def port(op,x,U):
    z=np.clip(x@U.T,-1,1)
    return op(z[:,:,0],z[:,:,1])
def traces(batch,U):
    return np.concatenate([port(op,x,U) for op,x,_ in batch])
def frames(batch):
    X=np.concatenate([x for _,x,_ in batch])
    Y=np.concatenate([y for _,_,y in batch])
    def rank(U):
        z=[]
        for op,x,_ in batch:
            px=np.clip(np.einsum('ntj,bkj->bntk',x,U),-1,1)
            z.append(op(px[...,0],px[...,1]))
        q=np.concatenate(z,axis=1)
        q-=q.mean(1,keepdims=True)
        b=q.swapaxes(1,2)
        gain=np.linalg.solve(b@q+np.eye(8)*2.4,(b@Y)[...,None])
        return np.mean(((q@gain)[...,0]-(Y-Y.mean()))**2,axis=1)
    v=initial();scores=rank(v)
    ref=v[scores.argmin()]
    # Optimize soft port coefficients in all six coordinates. Retain axis-aligned
    # alternatives if the small fitting improvement does not validate.
    cur=ref.copy()
    for d in (.25,.12,.06,.03):
        moves=(np.eye(6)*d).reshape(6,2,3)
        arr=np.concatenate((cur[None],cur+moves,cur-moves))
        arr=np.clip(arr,-1.,1.)
        cur=arr[rank(arr).argmin()]
    return [ref,cur]
def columns(x,z,style):
    # Variations of the output and its coupling to the input stream are separate axes.
    V=z/3.
    shared=(V[:,:,None]*x).reshape(len(z),-1)
    cols=[V]
    if style>=1:cols.append(shared)
    if style>=2:cols.extend([np.tanh(V)-V,V*V,np.mean(V,axis=1,keepdims=True)**2])
    if style==3:cols.extend([((np.tanh(V)-V)[:,:,None]*x).reshape(len(z),-1)])
    if style==4:
        i,j=np.triu_indices(8,k=1)
        cols.append((V[:,i,None]*x[:,j]).reshape(len(z),-1))
    return np.column_stack(cols)
def ridge(A,y,alpha):
    Z=A-A.mean(0)
    w=np.linalg.solve(Z.T@Z+alpha*len(A)*np.eye(A.shape[1]),Z.T@y)
    return w,float(y.mean()-A.mean(0)@w)
@dataclass
class Learned:
    frame:list
    order:int
    coeff:list
    intercept:float
    trace:dict
    def run(self,op,x):
        z=port(op,x,np.array(self.frame))
        return columns(x,z,self.order)@np.array(self.coeff)+self.intercept
    def export(self):return asdict(self)
    def calibrate(self,op,x,y):
        return rw.Calibrated(self,op,*rw.affine(self.run(op,x),y))
    def placebo(self):
        G=np.asarray(self.frame)
        return Learned(np.roll(G,1,axis=1).tolist(),self.order,self.coeff,self.intercept,self.trace)
def teach(batch,force_frame=None):
    """The learner chooses a port map, structure and amount of regularization.
    No after-change labels from the unseen device are used here.
    """
    X=np.concatenate([x for _,x,_ in batch])
    Y=np.concatenate([y for _,_,y in batch])
    assert len(batch) in (1,8)
    cut=288 if len(batch)==8 else 36
    support=batch[:6] if len(batch)==8 else [(batch[0][0],X[:cut],Y[:cut])]
    opts=frames(support) if force_frame is None else [force_frame]
    sims=[]
    for j,U in enumerate(opts):
        z=traces(batch,U)
        for style in range(5):
            H=columns(X,z,style)
            for reg in (.0005,.005,.04):
                w,b=ridge(H[:cut],Y[:cut],reg)
                residual=Y[cut:]-(H[cut:]@w+b)
                loss=float(np.mean(residual**2))
                sims.append((loss*(1+.008*style+.015*j),loss,j,style,reg))
    _,loss,k,s,r=min(sims)
    G=opts[k]
    Z=traces(batch,G)
    A=columns(X,Z,s)
    w,b=ridge(A,Y,r)
    return Learned(G.tolist(),s,w.tolist(),b,dict(risk=loss,step=r,refine=bool(k),
                           risk_linear=min(a[1] for a in sims if a[3]==0)))
def load(record):
    if 'frame' in record:return Learned(**record)
    return rw.Rewrite(**record)

