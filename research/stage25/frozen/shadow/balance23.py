"""Observation-only fitting of paired stock-flow recurrences.

Stock and flux units have a common scale ambiguity under a fitted sensor map.
Fix the gain on the first projection to one. Predict the history of inventories,
their common discharge and filtered versions as a basis for observation fitting.
"""
import numpy as np

_MODES = ("single", "exchange", "advance")
_FIELDS = ("angle", "skew", "ratio", "interaction", "bias", "base", "headroom",
           "left_cap", "right_cap", "start_left", "start_right", "keep_left",
           "keep_right", "smooth_level", "smooth_flux", "trigger", "advance")
_LOW = np.array([-7., -1., .15, -.8, -1.1, .25, -.15, .25, .10, 0., 0., .08, .08,
                 .04, .04, 0., .08])
_HIGH = np.array([7., 1., 3., .8, 1.1, 3., 2.8, 7., 4., 1., 1., 1., 1.,
                  .97, .97, 3., 2.])
_SCALE = np.array([.7, .6, 1., .6, .6, .9, .8, 2., 1., .5, .5, .4, .4,
                   .6, .6, 1., 1.])


def _states(u, q, clear=False):
    # Separate parameter and path axes, advancing all recurrences in parallel.
    (mode, orient, a, skew, ratio, h, bias, base, gap, m, n, fi, fj, r0, r1,
     level, flux, trigger, advance) = q.T
    x, y = u[:,:,:1], u[:,:,1:]
    left = x*np.cos(a)+y*np.sin(a)
    right = orient*(y*np.cos(a+skew)-x*np.sin(a+skew))
    arrivals = np.maximum(0., base+left*(1+h*right))
    supply = np.maximum(0., base+bias+ratio*right)
    capacity = base+gap
    n = np.where(mode==0, 0., n)
    start_a, start_b = m*fi, n*fj
    source, sink = start_a, start_b
    memory = (mode == 2)*advance
    lp = rp = fp = 0.
    out = np.empty((len(q),len(u),u.shape[1],7))
    for t in range(u.shape[1]):
        # Inputs compete for one discharge channel. Unused material may spill.
        # A credit line is activated by previous imbalance and repaid through
        # later inflows, including histories with zero requested discharge.
        resources = supply[:,t]+r1*sink
        pending = arrivals[:,t]+r0*source
        loan = memory*np.clip(source-trigger,0.,1.)
        transfer = np.clip(np.minimum(pending, resources+loan),0.,capacity)
        first = np.minimum(pending-transfer,m)
        second = np.minimum(resources-transfer,n)
        da, db, movement = first-start_a, second-start_b, transfer-base
        av = lp*level+(1-level)*da
        bv = rp*level+(1-level)*db
        fv = fp*flux+(1-flux)*movement
        out[:,:,t] = np.stack((da,db,movement,av,bv,fv,
                               left[:,t]*right[:,t]),axis=-1).swapaxes(0,1)
        if not clear:
            source,sink = first,second
            lp,rp,fp = av,bv,fv
    return out


def _objective(r,u,y):
    z = y-r.mean(0)
    n = len(z)*z.shape[1]
    h = np.zeros_like(z)
    h[:,1:] = z[:,:-1]
    response = z.reshape(n,-1)
    # Integrate the common nuisance variables out of each candidate fit.
    design = np.column_stack([np.ones(n),u.reshape(n,2),h.reshape(n,5)])
    reg = np.diag([.025,.035,.035]+[.28]*5)
    decoder = np.linalg.solve(design.T@design+reg,design.T)
    residual = response-design@(decoder@response)
    ridge = np.eye(7)*.03
    def objective(pop):
        X = _states(u,pop).reshape(len(pop),n,7)
        Xt = X.swapaxes(1,2)
        gram = Xt@X-(Xt@design)@(decoder@X)
        target = Xt@residual
        coef = np.linalg.solve(gram+ridge,target)
        return np.sum(target*coef,axis=(1,2))
    return objective


def _seeds(rng):
    size = 1024
    q = rng.uniform(_LOW,_HIGH,(size,len(_FIELDS)))
    ids = np.arange(size)
    modes = rng.choice(3,size,p=[.25,.5,.25])
    signs = rng.choice([-1.,1.],size)
    q[:,0] = rng.choice(np.arange(8),size)*np.pi/4
    q[ids%2==0,0] = rng.choice(np.arange(4),size//2)*np.pi/2
    q[:,1] = 0.
    q[:,2] = np.exp(rng.uniform(-.6,.6,size))
    q[:,3] = 0.
    q[:,4] = rng.choice([-.3,0.,0.,0.,.3],size)
    q[:,5] = rng.uniform(1.,2.,size)
    q[:,6] = rng.uniform(.08,1.15,size)
    q[:,7] = rng.uniform(1.,5.,size)
    q[:,8] = rng.uniform(.25,2.,size)
    q[:,9] = rng.choice([0.,0.,0.,.5],size)
    q[:,10] = rng.choice([0.,.5,1.,1.,1.],size)
    q[:,11:13] = rng.choice([1.,1.,1.,.6],size=(size,2))
    q[:,13:15] = rng.uniform(.25,.9,(size,2))
    # Keep a symmetric block of simple models as well as continuous draws.
    # Enumerate axis permutation, orientation and initially full/empty supply.
    # These start without drift, decay, or debt.
    g = np.arange(384)
    q[g,0] = (g%4)*np.pi/2
    signs[g] = np.where(g%8<4,1.,-1.)
    q[g,2] = np.take([.6,1.,1.5],(g//8)%3)
    q[g,4] = 0.
    q[g,6] = np.take([.2,.5,1.,1.8],(g//24)%4)
    q[g,8] = np.take([.50,1.,2.,4.],(g//96)%4)
    q[g,9] = 0.
    q[g,10] = 1.
    q[g,11:13] = 1.
    modes[g] = 1
    return np.column_stack([modes,signs,q])


def _record(row):
    k, orient, *q = row.tolist()
    d = dict(zip(_FIELDS,q))
    d.update(kind=_MODES[int(k)], handed=int(orient))
    if k<2:
        d.pop("trigger")
        d.pop("advance")
    if k==0:
        for key in ("right_cap","start_right","keep_right"):
            d.pop(key)
    return d


def _decode(spec):
    return np.asarray([[_MODES.index(spec["kind"]),spec["handed"],
                        *(spec.get(k,0.) for k in _FIELDS)]],dtype=float)


def features(spec,u,clear=False):
    return _states(np.asarray(u,float),_decode(spec),clear)[0]


def topology(spec):
    axes=[]
    for angle in [spec["angle"],spec["angle"]+spec["skew"]+np.pi/2]:
        axes.append([i for i,v in enumerate((np.cos(angle),np.sin(angle))) if abs(v)>1e-9])
    return dict(kind=spec["kind"], axes=axes, product=bool(spec["interaction"]),
                leak=[spec[k]<1. for k in ("keep_left","keep_right") if k in spec])


def stateful(spec):
    return True


def propose(r,u,y):
    """Fit candidates with a common score, preserving separate mode elites."""
    rng = np.random.default_rng(231205)
    score = _objective(np.asarray(r,float),np.asarray(u,float),np.asarray(y,float))
    q = _seeds(rng)
    value = score(q)
    for radius in (.33,.24,.17,.115,.082,.052,.036,.024,.016,.010,.006):
        order = np.argsort(-value,kind="stable")
        idx = order[:21]
        if radius>.04:
            idx = np.unique(np.r_[order[:12],
                np.concatenate([order[q[order,0]==j][:3] for j in range(3)])])
        elite = q[idx]
        trial = np.repeat(elite,14,axis=0)
        delta = rng.normal(size=(len(trial),len(_FIELDS)))*radius*_SCALE
        draw = (np.arange(len(trial))%14)[:,None]
        # Sparse steps retain exact zero skews, uncharged initial stocks and
        # intact histories until unlocking those parameters improves a fit.
        change = rng.random(delta.shape)<.6
        change[:,[1,4,9,10,11,12]] &= draw>=8
        change[:,0] &= draw[:,0]>=5
        change[draw[:,0]<4] &= rng.random((int((draw<4).sum()),len(_FIELDS)))<.42
        trial[:,2:] = np.clip(trial[:,2:]+delta*change,_LOW,_HIGH)
        values = score(trial)
        q = np.concatenate([elite,trial])
        value = np.concatenate([value[idx],values])
    return _record(q[value.argmax()])
