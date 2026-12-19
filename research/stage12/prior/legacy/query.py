"""Design actions from predicted responses of frozen operators. No generator access."""
from runtime import np,geometry,shrink,duel,SD,zero
from growth import trace, pick, Proposal, Curve, solve

class Design:
    def __init__(self,x,bank):
        self.x=x;self.ctx=c=trace(x)
        W=c.w.sum(2)
        self.bank=bank
        self.blank=not bank
        self.C=geometry(x)
        if bank:
            Z=np.vstack([(q(c.z)*c.w).sum(2) for q in bank])
            U=np.stack([Z,np.tile(W,(len(bank),1))],-1)
            self.mu=U.mean(1,keepdims=True)
            self.std=np.maximum(U.std(1,keepdims=True),1e-6)
            T=(U-self.mu)/self.std
            self.F=np.concatenate([T,np.ones((*T.shape[:2],1))],2)
            self.M=self.F.swapaxes(1,2)@self.F/len(x)
            self.C+=T[:,:,0].T@T[:,:,0]/len(T)
    def update(self,ids,y):
        X=self.F[:,ids]
        H=np.linalg.inv(X.swapaxes(1,2)@X+np.diag([.03,.15,.05]))
        R=X@H
        W=R.swapaxes(1,2)@y
        e=((X@W[...,None])[...,0]-y)/np.maximum(.04,1-(R*X).sum(2))
        risk=(e*e).mean(1)
        return W,H,risk
    def propose(self,ids,y):
        if not self.bank:return None
        W,H,r=self.update(ids,y)
        k=r.argmin();i=int(k%len(self.ctx));j=int(k//len(self.ctx))
        a,b=W[k,:2]/self.std[k,0]
        d=W[k,2]-self.mu[k,0]@np.array([a,b])
        return Proposal(i,self.bank[j],float(a),float(b),float(d),float(r[k]),j)
    def choose(self,measure,b,active):
        C=self.C.copy()
        ids=[];y=[]
        for step in range(b):
            score=C.diagonal().copy()
            if step<8:k=step
            else:
                if active and self.bank and step%4!=3:
                    W,H,loss=self.update(ids,np.asarray(y))
                    keep=np.argsort(loss)[:24]
                    L=loss[keep]
                    q=np.exp(-(L-L.min())/max(.055,.12*L.min()))
                    q/=q.sum()
                    A=self.F[keep];V=A@H[keep]
                    # Integrated parameter uncertainty reduction plus between-model ambiguity.
                    gain=((V@self.M[keep])*V).sum(2)/(1.+(V*A).sum(2))
                    means=(A@W[keep,:,None])[...,0]
                    gap=(means-q@means)**2
                    rank=q@(gap+gain*np.maximum(.25,L[:,None]))
                    score=rank/max(1.e-9,rank.mean())+.08*score/max(1.e-9,score.mean())
                score[ids]=-np.inf
                k=int(np.argmax(score))
            ids.append(k);y.append(measure(k));shrink(C,k)
        return ids,np.asarray(y)
    def learn(self,ids,y,rx,review):
        # Two precomputed forecasts. Standalone structural study: review against zero,
        # then let a frozen-source challenger displace the local fit.
        cold=pick(self.ctx.take(ids),y)['grow']
        warm=self.propose(ids,y)
        ctx=trace(rx)
        p=cold.call(ctx);q=warm.call(ctx) if warm is not None else None
        r=review()
        b=np.zeros_like(r)
        base=cold if duel(p,b,r) else zero
        win=q is not None and duel(q,p if base is cold else b,r)
        return base,(warm if win else base),win
