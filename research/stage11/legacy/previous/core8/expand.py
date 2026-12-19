"""Dimension expansion by sensitivity of a learned quadratic transition."""
import numpy as np
def local(x):
    k=x.shape[2]
    u=np.concatenate([x[:,:-1],x[:,1:]],axis=2)
    i,j=np.triu_indices(2*k)
    return np.concatenate([np.ones_like(u[:,:,:1]),u,u[:,:,i]*u[:,:,j]],axis=2)
def design(x,V,r):
    f=local(x@V)
    return np.einsum('t,ntp->np',r**np.arange(f.shape[1]-1,-1,-1),f)
def solve(x,y,V):
    # integrate a quadratic function of adjacent commands with one persistence parameter
    z=local(x@V)
    decay=np.linspace(.05,1.,39)
    F=np.einsum('dt,ntp->dnp',decay[:,None]**np.arange(z.shape[1]-1,-1,-1),z)
    size=F.shape[-1]
    G=np.linalg.inv(F.transpose(0,2,1)@F+.055*np.eye(size))
    W=F@G
    w=(W.transpose(0,2,1)@y)
    e=(F@w[:,:,None])[:,:,0]-y
    lever=np.sum(W*F,axis=2)
    cv=np.mean((e/np.maximum(.01,1-lever))**2,axis=1)
    i=np.argmin(cv)
    return cv[i],decay[i],w[i]
def fit_dimension(x,y):
    raw=solve(x,y,np.eye(3))
    w=raw[2]
    A=np.zeros((6,6));A[np.triu_indices(6)]=w[7:]
    M=np.column_stack([(A+A.T).reshape(2,3,6)[i] for i in range(2)]+[w[1:7].reshape(2,3).T])
    basis=np.linalg.svd(M,full_matrices=False)[0]
    results=[solve(x,y,basis[:,:d]) for d in (1,2,3)]
    rank=int(np.argmin([v[0] for v in results]))+1
    def model(k):
        _,r,w=results[k-1]
        return lambda X:design(X,basis[:,:k],r)@w
    return rank,basis,[model(k) for k in (1,2,3)]

