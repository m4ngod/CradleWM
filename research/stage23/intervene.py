"""A matched-prefix intervention changes history but holds the last three commands fixed."""
from learner import *
def contrasts(m,pairs):
    z=m.rollout(pairs.reshape(-1,8,2)).reshape(len(pairs),2,8,5)
    return z[:,0,-3:]-z[:,1,-3:]
def generate_pool(seed):
    rng=np.random.default_rng(seed)
    p=rng.uniform(-1.,1.,(64,2,8,2))
    p[:,1,-3:]=p[:,0,-3:]
    return p
def witness(a,b,pool,u):
    # Prefer a large reproducible directional difference, penalize an extreme
    # overall forecast. No observations on the proposed paths enter this score.
    x=contrasts(a,pool);y=contrasts(b,pool)
    d=x-y
    norm=lambda z:np.mean(z*z,axis=(1,2))
    spread=norm(d)
    div=norm(x)+norm(y)
    utility=spread/(.08+np.mean(div)+.33*div)
    dist=np.mean((pool[:,:,:,None,:]-u.transpose(1,0,2)[None,None])**2,axis=(2,4))
    coverage=dist.min(2).mean(1)+.4*np.mean((pool[:,0]-pool[:,1])**2,(1,2))
    return dict(active=int(utility.argmax()),random=0,cover=int(coverage.argmax())),x,y
def decision(x,y,obs):
    # Signed evidence towards the challenger. The scale measures instrumental
    # noise, not model or parameter uncertainty.
    d=y-x;target=obs[0,-3:]-obs[1,-3:]
    std=.06*np.sqrt(2.*np.sum(d*d))
    return float(np.sum(d*(target-.5*(x+y)))/max(std,1.e-9))
def rival(models,log,x):
    name=log['winner']
    a=models[name].rollout(x)
    for k in sorted(log['order'],key=log['values'].get):
        if k!=name and mae(a,models[k].rollout(x))>.04:return k
    return name
