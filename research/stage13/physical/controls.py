"""Controls fitted independently to the same data.

Only the engineering comparator receives the hand-written physical family.
The simulator's parameters are never passed to any fitter.
"""
import numpy as np

def affine(z,y):
    z=np.asarray(z)
    den=((z-z.mean(1,keepdims=True))**2).sum(1)
    gain=z@(y-y.mean())/(den+1.e-8)
    return gain,y.mean()-gain*z.mean(1)

def smooth(X,decays):
    h=np.zeros((len(decays),len(X)))
    for u in X.T:h=h*decays[:,None]+(1-decays[:,None])*u
    return h

def fixed(X,y,V,dy):
    grid=np.linspace(0,.98,50)
    scale,bias=affine(smooth(X,grid),y)
    j=np.mean(np.abs(smooth(V,grid)*scale[:,None]+bias[:,None]-dy),axis=1).argmin()
    return lambda W:smooth(W,grid[j:j+1])[0]*scale[j]+bias[j]

def expert(X,y):
    # A separate engineering oracle knows the recurrence family only.
    def path(u,widths):
        h=np.zeros((len(widths),len(u)))
        for x in u.T:
            h=np.clip(h,x-widths[:,None],x+widths[:,None])
        return h
    widths=np.linspace(0.,4.,801)
    z=path(X,widths);scale,bias=affine(z,y)
    j=(((z*scale[:,None]+bias[:,None]-y)**2).mean(1)).argmin()
    return lambda W:path(W,widths[j:j+1])[0]*scale[j]+bias[j]

def squared(A,B):
    return np.maximum(0.,(A*A).sum(1)[:,None]+(B*B).sum(1)[None,:]-2*A@B.T)

def kernel(X,y,V,dy):
    # KRR on the last eight displacement readings with temporal decay,
    # isotropic Gaussian width and ridge penalty selected on the same review.
    center=y.mean()
    A=X/4.;B=V/4.
    scores=[]
    for decay in (.20,.45,.70,1.0):
        w=decay**np.arange(7,-1,-1)
        d=squared(A*w,A*w);t=squared(B*w,A*w)
        for width in (.25,.5,1.,2.):
            K=np.exp(-.5*d/width**2)
            J=np.exp(-.5*t/width**2)
            for alpha in (.01,.08,.60):
                c=np.linalg.solve(K+np.eye(len(K))*alpha,y-center)
                err=np.mean(abs(J@c+center-dy))
                scores.append((err,w,width,c))
    _,w,width,c=min(scores,key=lambda a:a[0])
    return lambda W: np.exp(-.5*squared(W[:,-8:]/4.*w,A*w)/width**2)@c+center

