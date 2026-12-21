"""Residual pursuit over executable recurrent graphs. No world or task templates.

A newly selected node opens a new set of edges. Read the prior value of an
earlier node, interact it with a control, then compute a next value. All
operands come from actions or the previous tick. Literal and topology IDs
are separate. The interpreter, recurrence primitives and limits are fixed.
"""
import numpy as np
from engine17 import ridge, pulse, batch, Unit
from dataclasses import replace

def topology(op):
    if 'lut' in op:return ['table',op['axes']]
    return [[n['parent'],n['link'],[i for i,w in enumerate(n['w']) if abs(w)>1e-9],
             n['activation'],n['update'],n['a']!=0] for n in op['nodes']]

def activate(x,k):
    if k=='abs':return np.abs(x)
    if k=='sq':return x*x
    if k=='soft':return np.tanh(2*x)
    if k=='gate':return np.sign(x)
    if k=='id':return x
    raise ValueError(k)

def step(x,z,kind,a):
    if kind=='sum':return np.clip(a*z+x,-3.,3.)
    if kind=='band':return np.clip(z,x-a,x+a)
    if kind=='write':return np.where(abs(x)>a,np.sign(x),z)
    if kind=='cap':return np.clip(z+x,-a,a)
    raise ValueError(kind)

def execute(op,u,forget=False,cut=False):
    if 'lut' in op:
        w=np.asarray(op['lut'])
        p=(u[...,op['axes']]+1)*.5*(len(w)-1)
        j=np.clip(p.astype(int),0,len(w)-2)
        a=p-j
        if len(op['axes'])==1:
            return w[j]*(1-a)+w[j+1]*a
        i,k=j[...,0],j[...,1];f,g=a[...,0],a[...,1]
        return (((1-f)*w[i,k]+f*w[i+1,k])*(1-g)+((1-f)*w[i,k+1]+f*w[i+1,k+1])*g)[...,None]
    out=[]
    for node in op['nodes']:
        x=u@np.asarray(node['w'])+node['bias']
        if node['parent']>=0 and not (forget or cut):
            prev=out[node['parent']]
            if node['link']=='product':x[:,1:]*=prev[:,:-1];x[:,0]=0
            else:x[:,1:]+=prev[:,:-1]
        elif node['link']=='product':x*=0
        x=activate(x,node['activation'])
        y=np.zeros_like(x)
        z=np.zeros(len(u))
        for i in range(x.shape[1]):
            y[:,i]=step(x[:,i],z,node['update'],node['a'])
            if not forget:z=y[:,i]
        out.append(y)
    return np.stack(out,-1)

def surface(u,y,axes):
    # Learn a callable scalar function, then refit the enclosing transition.
    d=len(axes); x=u[...,axes].reshape(-1,d);v=y.reshape(-1,5)
    target=v-v.mean(0)
    _,eig=np.linalg.eigh(target.T@target)
    t=target@eig[:,-1]
    size=41 if d==2 else 81
    grid=np.stack(np.meshgrid(*([np.linspace(-1,1,size)]*d),indexing='ij'),-1).reshape(-1,d)
    def kernel(z):
        r=np.maximum((z*z).sum(1)[:,None]+(x*x).sum(1)[None,:]-2*z@x.T,0)
        return (np.exp(-2*r)+.28*np.exp(-13*r) if d==2 else
                np.exp(-14*r)+.35*np.exp(-180*r)+.2*np.exp(-950*r))
    weights=np.linalg.solve(kernel(x)+.006*np.eye(len(t)),t)
    lut=(kernel(grid)@weights).reshape([size]*d)
    return dict(nodes=[],lut=lut.tolist(),axes=axes)

def candidates(x):
    # Run all unary updates as a single batch along the feature dimension.
    kinds=['id','abs','sq','soft','gate']
    options=[('sum',0.),('sum',.56),('sum',.9),('sum',-.55),
             ('band',.32),('band',.7),('write',.48),('cap',.92)]
    products=[(j,t,a) for j in kinds for t,a in options
              if j=='id' or t=='sum' and a>=0]
    v=np.stack([activate(x,j) for j in kinds],-1)
    v=v[:,:,:,[kinds.index(j) for j,t,a in products]]
    seq=np.empty_like(v);z=0.
    a=np.asarray([b for _,_,b in products])
    for i in range(8):
        p=v[:,i]
        h=np.clip(a*z+p,-3.,3.)
        h[...,4:6]=np.clip(z if i==0 else z[...,4:6],p[...,4:6]-a[4:6],p[...,4:6]+a[4:6])
        h[...,6]=np.where(abs(p[...,6])>a[6],np.sign(p[...,6]),0. if i==0 else z[...,6])
        h[...,7]=np.clip(p[...,7]+(0. if i==0 else z[...,7]),-a[7],a[7])
        seq[:,i]=h
        z=h
    return seq.reshape(-1,x.shape[2]*len(products)),products

def grow(U,Y):
    u=U.reshape(-1,2)
    v=Y.reshape(-1,5)
    axes=np.array([[1.,0.],[0.,1.],[.7071,.7071],[.7071,-.7071]])
    # Include drive directions inferred from both linear and second moments.
    m=ridge(u,v-v.mean(0),.15)
    l=np.linalg.eigh(m@m.T)[1][:,-1]
    weight=np.linalg.svd(v-v.mean(0),full_matrices=False)[0][:,0]
    d=np.linalg.eigh(u.T@(u*weight[:,None]))[1].T
    w=np.concatenate([axes,[l],d])
    w*=np.sign(w[np.arange(len(w)),np.abs(w).argmax(1)])[:,None]
    proj=np.stack([U@axis for axis in w],axis=-1)  # match single-vector projection in execute at zero
    rel=np.zeros(len(w))
    low,high=np.quantile(proj,[.25,.75],axis=(0,1))
    x=np.concatenate([proj,proj-low,proj-high],2)
    labels=[(i,b,-1,'none') for b0 in [rel,-low,-high] for i,b in enumerate(b0)]
    V,spec=candidates(x)
    # Remove effects already predictable by a memoryless linear model.
    A=np.column_stack([np.ones(len(u)),u,np.tile(pulse(8),(len(U),1))])
    nodes=[];features=[]
    for depth in range(5):
        Q=np.linalg.qr(A,mode='reduced')[0]
        resid=v-Q@(Q.T@v)
        # Orthogonal matching pursuit with a penalty for redundant signals.
        rem=V-Q@(Q.T@V)
        gain=((resid.T@rem)**2).sum(0)/((rem**2).sum(0)+.23)
        j=int(gain.argmax())
        if gain[j]<=1e-9:break
        k,op=divmod(j,len(spec))
        axis,b,parent,link=labels[k]
        mode,rec,a=spec[op]
        node=dict(w=w[axis].tolist(),bias=float(b),parent=parent,link=link,activation=mode,update=rec,a=a)
        nodes.append(node)
        signal=V[:,j]
        features.append(signal)
        A=np.column_stack((A,signal))
        if depth==4:break
        prev=np.zeros_like(proj[:,:,:1])
        prev[:,1:,0]=signal.reshape(-1,8)[:,:-1]
        # Candidates with this dependency did not exist at the prior depth.
        z=np.concatenate((proj*prev,proj+prev),axis=2)
        new,_=candidates(z)
        V=np.column_stack((V,new))
        labels.extend((i,0.,depth,link) for link in ('product','add') for i in range(len(w)))
    if not nodes:return None
    g=dict(nodes=nodes)
    np.testing.assert_allclose(execute(g,U).reshape(len(u),-1),np.stack(features,-1),atol=1e-9)
    return g

def bind(base,u,y,op,feedback):
    x,a,_,v=batch(u,y,base.sensor,1)
    z=execute(op,u).reshape(len(v),-1)
    drive=np.eye(9)[:,:2]
    f=np.column_stack((x,a[:,0,:2],np.ones(len(x)),np.tile(pulse(8),(len(u),1)),z))
    weight=ridge(f,v,np.r_[np.full(5,.32 if feedback else 1e10),.15,.15,.16,.45,.55,1.,np.full(z.shape[1],.18)])
    m=Unit(weight[:5] if feedback else np.zeros((5,5)),weight[7],drive,weight[5:7],
           weight[8:11],base.sensor,[],np.zeros((0,5)))
    return m,op,weight[11:]

