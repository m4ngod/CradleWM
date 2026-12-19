"""A trainable scalar memory from end responses. No hardcoded play operator."""
import numpy as np
def recurrence(z,W,grad=False):
    # z is a matrix of observed projections, centered at the first step.
    # h' = a*h+b*x+c*xprev + d + e*du^2
    #      + sum_j v_j relu(A_j h + B_j x + C_j xprev + D_j)
    z=z-z[:,:1]; n=len(W);s=np.zeros((n,len(z)))
    H=W[:,5:].reshape(n,2,5)
    if grad:J=np.zeros((n,len(z),15))
    for t in range(1,z.shape[1]):
        u=z[None,:,t];v=z[None,:,t-1]
        basis=np.empty((n,len(z),5))
        basis[:,:,0]=s;basis[:,:,1]=u;basis[:,:,2]=v
        basis[:,:,3]=1.;basis[:,:,4]=(u-v)**2
        raw=basis[:,:,:4]@H[:,:,:4].transpose(0,2,1)
        act=np.maximum(0.,raw)
        if grad:
            f=(raw>0)*H[:,None,:,4]
            mult=W[:,:1]+(f*H[:,None,:,0]).sum(2)
            J*=mult[:,:,None]
            J[:,:,:5]+=basis
            K=J[:,:,5:].reshape(n,len(z),2,5)
            K[:,:,:,:4]+=f[:,:,:,None]*basis[:,:,None,:4]
            K[:,:,:,4]+=act
        s=(basis@W[:,:5,None])[:,:,0]+(act@H[:,:,4,None])[:,:,0]
    return (s,J) if grad else s
def fit_state(X,y,q):
    rng=np.random.default_rng(82419)
    k=24; yscale=max(.75,np.sqrt(np.mean(y*y))); Y=y/yscale
    W=rng.normal(0,.42,(k,15))
    W[:,0]=rng.uniform(.05,.97,k);W[:,3:5]*=.2
    Z=X@q
    b=(Z[:,-1]-Z[:,0])
    W[:,1]+=Y@b/(b@b+.01)
    lam=np.full(k,.35)
    def cost(P,yhat):return ((Y-yhat)**2).sum(1)+.034*(P*P).sum(1)
    eye=np.eye(15)
    for step in range(42):
        pred,J=recurrence(Z,W,True)
        JT=J.swapaxes(1,2)
        d=np.linalg.solve(JT@J+eye*(lam+.034)[:,None,None],JT@(Y-pred)[:,:,None]-.034*W[:,:,None])
        T=np.clip(W+d[:,:,0],-3.,3.)
        accepted=cost(T,recurrence(Z,T))<cost(W,pred)
        W[accepted]=T[accepted]
        lam=np.clip(lam*np.where(accepted,.56,3.5),.001,1.e5)
    c=cost(W,recurrence(Z,W))
    ids=np.argsort(c)[:5]; w=W[ids]
    p=np.exp((c[ids[0]]-c[ids])/max(.06,2*(.495/yscale)**2))
    p=p/p.sum()
    def predict(A):return yscale*(p@recurrence(A@q,w))
    return predict

