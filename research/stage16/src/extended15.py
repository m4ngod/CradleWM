"""Post-A/B research variant. Same interface across device and component tests.
Two changes are supplied here: stable state-dependent dynamics and the possibility
of inventing operations with two arguments. Controls can disable each.
"""
from dataclasses import dataclass,replace,asdict
import numpy as np
from cwm15 import (World,Reader,collect,score,select,category,tup,readout,
                   remeasure,batch,combine,recall,SIGMA)
from language15 import (Law,Primitive,basic,solve,digest,discover,call_library,
                        fixed_candidates)

AXES=np.linspace(-1,1,31)
BINDINGS=tuple(a*np.array([i,j]) for a in (np.eye(2),np.eye(2)[::-1])
               for i in (1,-1) for j in (1,-1))


@dataclass(frozen=True)
class Surface:
    values: tuple

    @property
    def key(self):
        return digest(self.values)

    def __call__(self,v):
        x=(np.clip(v,-1.,1.)+1)*15
        i=np.minimum(29,x.astype(int))
        a,b=(x-i).T
        p,q=i.T
        z=np.asarray(self.values)
        return ((1-a)*((1-b)*z[p,q]+b*z[p,q+1])+a*((1-b)*z[p+1,q]+b*z[p+1,q+1]))


def flow(z,u,kind):
    x=np.column_stack((np.ones(len(z)),z))
    if kind=="raw":
        k=u
    else:
        k=np.column_stack((u,abs(u)))
    return np.column_stack((x,(k[:,:,None]*x[:,None,:]).reshape(len(z),-1)))


@dataclass(frozen=True)
class Transition:
    basis: str
    weights: tuple
    op: object=None
    direction: tuple=()
    radius: float=0.

    @property
    def key(self):
        return digest(asdict(self))

    def __call__(self,z,u):
        if self.basis=="surface":
            a=np.column_stack((basic(z,u,"linear"),self.op(u@np.asarray(self.direction))))
            return np.clip(a@self.weights,-15.,15.)
        if self.basis=="bounded":
            a=basic(z,u,"second")
        else:
            a=flow(z,u,self.basis)
        nxt=a@self.weights
        scale=np.linalg.norm(nxt,axis=1)/self.radius
        return nxt/np.maximum(1,scale[:,None])


def restore(obj):
    l,s=obj["law"],obj["sensor"]
    if "radius" not in l:
        return World.restore(obj)
    op=Surface(tup(np.asarray(l["op"]["values"]))) if l["op"] is not None else None
    direction=tup(np.asarray(l["direction"])) if l["direction"] else ()
    return World(Transition(l["basis"],tuple(map(tuple,l["weights"])),op,direction,l["radius"]),
                 tuple(obj["state"]),Reader(tuple(map(tuple,s["matrix"])),tuple(s["offset"])))


def radial(a,b,width):
    d=np.square(a[:,None,:]-b[None,:,:]).sum(axis=2)
    return np.exp(-.5*d/(width*width))


def joint(z,u,y):
    """Infer one component in the joint control plane from noisy transitions."""
    x=np.column_stack((np.ones(len(z)),z))
    remove=np.eye(len(u))-x@np.linalg.pinv(x)
    rhs=remove@y
    best=None
    for width in (.18,.34,.62,1.):
        k=radial(u,u,width)
        centered=remove@k@remove
        for ridge in (.012,.13):
            coef=remove@np.linalg.solve(centered+ridge*np.eye(len(u)),remove)
            delta=coef@y
            w=remove@k@delta
            h=np.diag(k@coef)
            risk=float(((rhs-w)**2).mean()/max(.12,1-h.mean())**2)
            if best is None or risk<best[0]:
                vec=np.linalg.svd(w,full_matrices=False)[2][0]
                best=risk,width,delta@vec
    _,width,weights=best
    grid=np.stack(np.meshgrid(AXES,AXES,indexing="ij"),-1).reshape(-1,2)
    values=radial(grid,u,width)@weights
    values=(values-values.mean())/max(1.e-6,values.std())
    values*=np.sign(values[abs(values).argmax()])
    surface=Surface(tup(values.reshape(len(AXES),len(AXES))))
    return bind(z,u,y,[surface],False)


def bind(z,u,y,ops,reorient=True):
    a=basic(z,u,"linear")
    best=None
    for op in ops:
        for direction in (BINDINGS if reorient else [np.eye(2)]):
            w,e=solve(np.column_stack((a,op(u@direction))),y)
            if best is None or e<best[0]:
                best=e,Transition("surface",w,op,tup(direction))
    return None if best is None else best[1]


def adapt(data,parent=None,library=(),*,stability=True,joint_ops=True):
    ys=data.ys()
    H=parent.sensor if parent else readout(ys)
    reset=tup(H.inverse(data.reset.mean(0)))
    state=parent.state if parent else reset
    z=H.inverse(data.before)
    y=H.inverse(data.after)
    u=data.u
    proposals={}
    if parent:
        proposals.update(keep=parent,state=replace(parent,state=reset))
        for j in range(5):
            proposals["sensor"+str(j)]=replace(parent,sensor=remeasure(H,ys,j))
    for _,law in fixed_candidates(z,u,y):
        if stability and law.basis=="second":
            continue
        proposals["law-"+law.basis]=World(law,state,H)
    if stability:
        bound=float(np.maximum(1.,1.10*np.linalg.norm(H.inverse(ys),axis=1).max()))
        for kind in ("raw","rectified","bounded"):
            a=basic(z,u,"second") if kind=="bounded" else flow(z,u,kind)
            w,_=solve(a,y)
            proposals["law-"+kind]=World(Transition(kind,w,radius=bound),state,H)
    new=discover(z,u,y)
    if new:
        proposals["law-new"]=World(new,state,H)
    if joint_ops:
        proposals["law-pair"]=World(joint(z,u,y),state,H)
    ops=list(library)
    if parent and parent.law.op is not None:
        ops.append(parent.law.op)
    one=call_library(z,u,y,[op for op in ops if type(op) is Primitive])
    if one:
        proposals["law-reuse"]=World(one,state,H)
    if joint_ops:
        two=bind(z,u,y,[op for op in ops if type(op) is Surface])
        if two:
            proposals["law-rebind"]=World(two,state,H)
    losses={k:score(p,data) for k,p in proposals.items()}
    def price(k):
        cost=losses[k]+(.012 if proposals[k].law.op is not None and category(k)=="law" else 0.)
        if parent:
            cost+=dict(keep=0.,state=.085,sensor=.07,law=.075)[category(k)]
        return cost
    chosen=min(losses,key=price)
    best=proposals[chosen]
    plain=min((k for k,v in proposals.items() if not v.law.op or category(k)!="law"),key=price)
    before=parent.keys() if parent else {}
    changes=[k for k,v in best.keys().items() if before.get(k)!=v]
    reason=category(chosen)
    if parent:
        assert changes==([reason] if reason!="keep" else [])
        if H.redundancy()<.18:
            reason="undecided"
    promote=chosen in ("law-new","law-pair") and losses[chosen]<min(
            losses[plain]*.9,losses[plain]-.025)
    return best,dict(choice=chosen,diagnosis=reason,promote=bool(promote),losses=losses,
                     changed=changes,after=best.keys(),before=before,export=best.export())


def learn(observe,*,budget=48,seed=15,parent=None,library=(),active=True,
          stability=True,joint_ops=True):
    data,audit=collect(observe,seed,budget,parent,active)
    w,info=adapt(data,parent,library,stability=stability,joint_ops=joint_ops)
    info.update(audit)
    return w,info

