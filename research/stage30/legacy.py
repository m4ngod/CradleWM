"""Stage 27 numerical primitives, extracted for a NumPy-only replay. See ORIGIN.json."""
import numpy as np
def pathset(job):
    f,j,b,c=job
    rng=np.random.default_rng([270410,f,j,b])
    unif=lambda shape:rng.uniform(-1,1,shape)
    noise=lambda n:rng.normal(0,.035,(n,8,5))
    train=rng.uniform(-.23,.23,(12,8,2));eps=noise(12)
    pool=unif((6,32,2,8,2));pool[:,:,1,5:]=pool[:,:,0,5:]
    errs=noise(18)
    independent=unif((5,32,2,8,2))
    rot=np.linalg.qr(rng.normal(size=(5,5)))[0]
    target=unif((3,8,2));teps=noise(3)
    a=rng.random((128,8,1))
    x,y=train.reshape(96,2)[rng.integers(0,96,(2,128,8))]
    tests=dict(I=a*x+(1-a)*y)
    tests.update({label:unif((128,32 if label=='L' else 8,2)) for label in ('V','S','R','align','L')})
    return train,eps,pool,errs,independent,rot,target,teps,tests
def make_bank(x,narrow):
    units=[]
    for theta in np.arange(12)*2*np.pi/12:
        v=np.array([np.cos(theta),np.sin(theta)])
        mx=(x.reshape(-1,2)@v).max()
        for f in (0.,.25,.5,.7):
            cut=mx+(abs(v).sum()-mx)*f
            if narrow:
                for k in (0.,.45,.78,.95,-.6):units.append([*v,cut,k,1,0])
                for k in (.65,.96):units.append([*v,cut,k,1,3])
            else:
                for k in (-.55,0.,.45,.8,.96):
                    for exponent in (1,2):units.append([*v,cut,k,exponent,0])
                for k in (.4,.8,.98):
                    for kind in (1,2):units.append([*v,cut,k,1,kind])
    assert len(units)==(336 if narrow else 768)
    return np.array(units)
def state(x,W):
    if not len(W):return np.zeros((*x.shape[:2],0))
    drive=np.maximum(np.einsum('ntd,kd->ntk',x,W[:,:2])-W[:,2],0)
    drive[:,:,W[:,4]==2]**=2
    out=np.empty_like(drive)
    exp=W[:,5];sat=(exp==1)|(exp==3)
    z=np.zeros_like(drive[:,0,:])
    for t in range(x.shape[1]):
        new=z*W[:,3]+drive[:,t]
        new[:,sat]=np.tanh(new[:,sat]*np.where(exp[sat]==1,1.7,1.8))
        out[:,t]=new;out[:,t,exp==2]=z[:,exp==2]
        z=new
    return out
def linear(x):return np.concatenate((np.ones((*x.shape[:2],1)),x),-1)
def solve(x,y,pen=.01):
    p=x.shape[-1]
    if not p:return np.zeros((0,5))
    return np.linalg.lstsq(np.vstack([x.reshape(-1,p),np.eye(p)*np.sqrt(pen)]),
                           np.vstack([y.reshape(-1,5),np.zeros((p,5))]),rcond=None)[0]
def sparse(x,y,w,k):
    # Compute reductions with the orthogonal projection in augmented least squares.
    z=state(x,w).reshape(-1,len(w));Y=y.reshape(-1,5)
    ids=[];xy=z.T@Y;den=np.sum(z*z,axis=0)+.01
    for _ in range(k):
        if ids:
            B=z[:,ids]
            q=np.linalg.qr(np.vstack([B,.1*np.eye(len(ids))]),mode='reduced')[0][:len(z)]
            proj=q.T@z
            nom=xy-proj.T@(q.T@Y)
            div=den-np.sum(proj**2,axis=0)
        else:nom=xy;div=den
        vals=np.sum(nom**2,axis=1)/div
        vals[ids]=-np.inf
        i=int(vals.argmax())
        if vals[i]<.05:break
        ids.append(i)
    return w[ids],solve(z[:,ids],Y)
def instant(x,W):
    # Same 12 directions x 4 support-dependent offsets. Replace 16 recursive basis
    # variants at each knot by 16 different strictly instantaneous functions.
    knot=W[::16]
    z=np.maximum(x@knot[:,:2].T-knot[:,2],0)
    bank=[z,z*z,z*z*z,np.sqrt(z)]
    bank.extend(np.tanh(k*z) for k in (.5,1.,1.7,2.5,4.,8.))
    bank.extend(z/(1+k*z) for k in (.25,.5,1.,2.,4.,8.))
    return np.stack(bank,axis=-1).reshape(len(x),x.shape[1],768)
def forward(x,y):
    # Conditional ridge reduction, exactly six entries to match the deployed bank.
    z=x.reshape(-1,768);Y=y.reshape(-1,5);ids=[];gains=[]
    for _ in range(6):
        if ids:
            B=z[:,ids]
            q=np.linalg.qr(np.vstack([B,.1*np.eye(len(ids))]),mode='reduced')[0][:len(z)]
            yz=z.T@Y-(q.T@z).T@(q.T@Y)
            div=.01+(z*z).sum(0)-((q.T@z)**2).sum(0)
        else:yz=z.T@Y;div=.01+(z*z).sum(0)
        gain=(yz*yz).sum(1)/div
        gain[ids]=-np.inf
        ix=int(np.argmax(gain));gains.append(float(gain[ix]));ids.append(ix)
    return ids,gains
def hist(x):
    return x[...,0,-3:,:]-x[...,1,-3:,:]
def scores(p,q,pool,history):
    # batch of pools axes [..., choice, 2, time, dim], one observed training set
    def a(x):return np.mean(abs(x),(-3,-2,-1))
    h=np.mean(abs(hist(q-p)),(-2,-1));l=a(p-q);s=.35+a(p)+a(q)
    d=np.mean((pool[...,None,:,:]-history)**2,(-2,-1))
    return dict(random=np.zeros_like(l),coverage=d.min(-1).mean(-1)+.4*np.mean((pool[...,0,:,:]-pool[...,1,:,:])**2,(-2,-1)),
                energy=np.sum(pool**2,(-1,-2,-3)),L1=l,L2=np.sum((p-q)**2,(-3,-2,-1)),H1=h,
                eq4=(h+.45*l)/s,noH=.45*l/s,noLevel=h/s,noNorm=h+.45*l,H2=np.sum(hist(q-p)**2,(-1,-2)))
def loss(x):
    return .58*np.mean(abs(x),(-3,-2,-1))+.42*np.mean(abs(x[...,-1,:]),(-2,-1))
def pool(rng,n=64):
    a=rng.uniform(-1,1,(n,2,8,2))
    a[:,1,-3:]=a[:,0,-3:]
    return a
