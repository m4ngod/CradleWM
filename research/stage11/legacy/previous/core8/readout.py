import numpy as np
import learner as L

def regression(X,y,q):
    # Candidate causal linear filters and nonlinear regressions, all from a single drive.
    def features(A):
        z=A@q
        d=np.diff(z,axis=1)
        one=np.ones((len(A),1))*.3
        f=L.features(A,q[None])[0]
        return [np.c_[d,one], np.c_[d*d,one],np.c_[z,one], f, np.c_[f,d*d]]
    F=features(X)
    preds=[]; costs=[]; params=[]
    for j,f in enumerate(F):
        k=f@f.T
        for ratio in (.012,.12):
            a=ratio*max(k.trace()/len(y),1.e-4)
            H=np.linalg.inv(k+a*np.eye(len(y)))
            w=H@y
            costs.append(np.mean((w/H.diagonal())**2))
            params.append((j,f.T@w))
    temperature=max(.16,min(costs)*.23)
    prob=np.exp(-(np.array(costs)-min(costs))/temperature);prob/=prob.sum()
    def predict(A):
        U=features(A)
        return sum(p*(U[j]@w) for p,(j,w) in zip(prob,params))
    return predict

