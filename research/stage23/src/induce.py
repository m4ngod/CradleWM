"""Grow a state graph against conditional transition residuals. No simulator dependencies."""
import numpy as np
from dataclasses import dataclass
import hashlib,json

def dump(o):
    return json.dumps(o,sort_keys=True,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
def key(o):return hashlib.sha256(dump(o).encode()).hexdigest()
def topology(nodes):
    # Ignore weights, cutpoints and rates. Retain control support and actual dependencies.
    if nodes and nodes[0]['op']=='split':
        return [{'op':'split','terms':[i for i,w in enumerate(nodes[0]['coef']) if w!=0]}]
    return [dict(op=a['op'],axes=[j for j,w in enumerate(a['axis']) if abs(w)>1e-9],
        integrate=a['pole']!=0,link=a['parent'],hold=a['gap']>0,tail=a['tail']>0) for a in nodes]
def last(a):
    z=np.zeros_like(a);z[:,1:]=a[:,:-1]
    return z
def filt(x,p):
    b=np.empty_like(x)
    v=0.
    for t in range(x.shape[1]):
        v=x[:,t]+p*v
        b[:,t]=v
    return b

def run_batch(u,par,base,clear=False):
    angle,p,op,at,off,parent,strength,tail=par.T
    u0=u@np.array([np.cos(angle),np.sin(angle)])
    if clear:p=p*0
    u1=np.where(op==2,np.tanh(1.45*u0),u0)
    level=filt(u1,p)
    if np.any(op==3):
        slow=filt(level,.78)*.22 if not clear else level*.22
        level=np.where(op==3,level-.7*slow,level)
    x=np.where(op==1,np.abs(level),level)
    if len(base):
        z=np.stack([np.zeros_like(base[0]),*base],-1)
        x+=last(z)[:,:,parent.astype(int)+1]*(strength if not clear else 0.)
    # A continuous accumulator can be recruited instead of a switch.
    state=np.empty_like(x)
    prev=0.
    for t in range(x.shape[1]):
        now=x[:,t]
        prev=(now>np.where(prev,off,at)) if not clear else (now>at)
        state[:,t]=prev
    state=np.where(op==4,np.tanh(1.4*level),state)
    if np.any(tail):
        state=filt(state,tail if not clear else 0.)*(1-tail)
    return state,level

NAMES=['project','magnitude','saturate','contrast','continuous']
def unpack(par):
    a,p,op,on,off,pa,g,t=par
    return dict(axis=[float(np.cos(a)),float(np.sin(a))],pole=float(p),op=NAMES[int(op)],
                on=float(on),gap=float(on-off),parent=int(pa),gain=float(g),tail=float(t))
def pack(q):
    return [np.arctan2(q['axis'][1],q['axis'][0]),q['pole'],NAMES.index(q['op']),q['on'],
        q['on']-q['gap'],q['parent'],q['gain'],q['tail']]
def execute(nodes,u,clear=False,cut=False):
    if nodes and nodes[0]['op']=='split':
        from partition import decode
        h=decode(nodes[0],u,clear)
        return [h],[h]
    signals=[];levels=[]
    for i,q in enumerate(nodes):
        assert -1<=q['parent']<i
        a=pack(q)
        if cut:a[5]=-1;a[6]=0.
        z,l=run_batch(u,np.array([a]),signals,clear)
        signals.append(z[:,:,0]);levels.append(l[:,:,0])
    return signals,levels

def design(u,nodes,style,clear=False,cut=False):
    n,t,_=u.shape
    z,levels=execute(nodes,u,clear,cut)
    basic=[np.ones((n,t)),*u.transpose(2,0,1)]
    if style in ('wide','mode','mix','lag'):
        a,b=u.transpose(2,0,1)
        basic.extend([.7*(np.tanh(1.55*a)-a),.7*(np.tanh(1.55*b)-b),a*b*.45])
    extra=[]
    for j,(g,l) in enumerate(zip(z,levels)):
        extra.append(g)
        if style in ('mode','mix'):
            extra.extend([g*u[...,0],g*u[...,1]])
        if style in ('lag','mix'):
            extra.extend([l*.6,last(g) if not clear else 0.*g,l*g*.6])
        if style=='energy':extra.extend([l*.6,np.abs(l)*.6,l*g*.6])
        if j and style in ('mix','mode'):extra.append(g*z[0])
    r=np.stack(basic+extra,-1)
    return r,z

@dataclass
class Fit:
    nodes:list
    style:str
    offset:np.ndarray
    w:np.ndarray
    clip:np.ndarray
    instant:bool=False
    def rollout(self,u,clear=False,cut=False):
        clear=clear or self.instant
        x,z=design(u,self.nodes,self.style,clear,cut)
        n,t=u.shape[:2]
        h=self.w.shape[0]-x.shape[2]
        out=x@self.w[h:]
        prev=np.zeros((n,5))
        for i in range(t):
            cur=out[:,i]+prev@self.w[:5]
            if self.style=='mode':
                for j,g in enumerate(z):
                    cur+=(prev@self.w[5+5*j:10+5*j])*g[:,i,None]
            prev=np.clip(cur,-self.clip,self.clip)
            out[:,i]=prev
        return out+self.offset

def reg(x,y,pen):
    return np.linalg.solve(x.T@x+np.diag(np.broadcast_to(pen,x.shape[1])),x.T@y)

def fit(r,u,y,nodes,style,instant=False):
    offset=r.mean(0);v=y-offset
    x,z=design(u,nodes,style,instant)
    prev=last(v)
    parts=[prev]
    if style=='mode':parts.extend(prev*g[:,:,None] for g in z)
    A=np.concatenate([*parts,x],axis=-1).reshape(len(u)*8,-1)
    penalty=np.full(A.shape[1],.068 if len(u)>=6 else .26)
    penalty[:5]*=1.6
    if style=='mode':penalty[5:5+5*len(z)]*=2
    w=reg(A,v.reshape(-1,5),penalty)
    return Fit(nodes,style,offset,w,np.maximum(.8,2.2*abs(v).max((0,1))),instant)

def seeds():
    # These are scalar primitive arguments, not stored state sequences.
    directions=np.arange(16)*np.pi/8
    pars=[]
    for a in directions:
        for p in [0.,.32,.58,.80,.94]:
            for op in (0,1,2,3,4):
                if op==1 and a>=np.pi:continue
                if op==4:
                    if p:pars.append((a,p,op,0.,0.,-1,0.,0.))
                    continue
                for on in (.22,.42,.65,.92,1.22):
                    for m in ((.05,.43,.84) if op==1 else (-1.,-.35,.2,.75)):
                        pars.append((a,p,op,on,on*m,-1,0.,0.))
    return np.asarray(pars)
GRID=seeds()
def score_factory(u,y,r,nodes):
    v=y-r.mean(0);z=last(v)
    base,prev=design(u,nodes,'mode')
    X=np.concatenate([z,*[z*s[...,None] for s in prev],base],-1).reshape(len(u)*8,-1)
    Y=v.reshape(-1,5)
    res=Y-X@reg(X,Y,.14)
    # Score how much a new state would explain beyond the current transition.
    Q=np.linalg.svd(X,full_matrices=False)
    Q=Q[0][:,Q[1]>.03]
    rr=np.column_stack([res,res*u[...,0,None].reshape(-1,1),res*u[...,1,None].reshape(-1,1)])
    def score(par):
        S=run_batch(u,par,prev)[0].reshape(len(Y),-1)
        G=S.T@rr
        energy=np.maximum((S*S).sum(0)-((Q.T@S)**2).sum(0),0.)
        z1=(G[:,:5]**2).sum(1)/(energy+.23)
        z2=(G[:,5:]**2).sum(1)/(.35*(S*S).sum(0)+.6)
        return z1+.65*z2
    return score

def propose(u,y,r,nodes,rng):
    score=score_factory(u,y,r,nodes)
    par=GRID
    if nodes:
        roots=par[(par[:,2]==0)&(par[:,1]<=.58)][::3]
        add=[]
        for i in range(len(nodes)):
            for gain in [-.55,.55]:
                more=roots.copy();more[:,5]=i;more[:,6]=gain
                add.append(more)
        par=np.vstack([par,*add])
    vals=score(par)
    elites=np.argsort(-vals,kind='stable')[:72]
    best=par[elites]
    for rad in [.23,.095,.035]:
        trial=np.repeat(best,10,axis=0)
        noise=rng.normal(size=(len(trial),5))*rad
        trial[:,0]+=noise[:,0]
        trial[:,1]=np.clip(trial[:,1]+.69*noise[:,1],-.65,.97)
        trial[:,3]=np.clip(trial[:,3]+noise[:,2],.02,2.6)
        trial[:,4]=np.minimum(trial[:,3]-.015,np.clip(trial[:,4]+noise[:,3],-2.5,2.4))
        trial[:,6]+=noise[:,4]*(trial[:,5]>=0)
        trial[trial[:,2]==4,3:5]=0.
        pars=np.vstack([best,trial])
        v=score(pars)
        top=np.argsort(-v,kind='stable')[:72]
        best=pars[top]
    # Fit a wider margin among parameter settings that give the same bit sequence.
    best0=best[0].copy()
    mask=(best[:,2]==best0[2]) & (best[:,5]==best0[5]) & (np.cos(best[:,0]-best0[0])>.9)
    nearby=best[mask].copy()
    nearby[:,0]=best0[0]+np.angle(np.exp(1j*(nearby[:,0]-best0[0])))
    center=np.median(nearby,axis=0)
    if score(center[None])[0]>=.998*score(best0[None])[0]:best0=center
    free=np.tile(best0,(6,1));free[:,7]=[0.,.18,.35,.52,.69,.84]
    free=free[np.argmax(score(free))]
    return unpack(free)

def grow(r,u,y,depth=3):
    rng=np.random.default_rng(210431)
    graph=[]
    for _ in range(depth):
        graph.append(propose(u,y,r,graph,rng))
    return graph
