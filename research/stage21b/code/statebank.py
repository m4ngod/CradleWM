"""Sparse induction of nonlinear command-driven state recurrences.

Each candidate is a directed computation, with optional feedback from a
previously built node at t-1. The generator does not read simulator metadata.
Readout fitting and validation on other trajectories are left to the caller.
"""
import numpy as np

# A pool element encodes projection angle, drive transform, recurrence,
# pole, width, parent index, input from parent, gain.
_DRIVE = ("signed", "magnitude", "square", "positive", "difference")
_OP = ("lag", "bounded", "play", "peak", "oscillator", "shunt",
       "relay", "spikes", "toggle", "onset", "delay")
_JOIN = ("none", "sum", "product")
def _grid():
    rows = []
    for j in range(8):
        for drive in range(5):
            if j >= 4 and drive in (1, 2):
                continue
            def add(op, rates, scales):
                for p in rates:
                    for s in scales:
                        rows.append([np.pi*j/4, drive, op, p, s, -1., 0., 0.])
            add(0, [.34,.67,.9], [1.])
            add(1, [.7,.97], [.4,.88,1.6])
            add(2, [1.], [.18,.45,.72])
            add(3, [.57,.86,.99], [1.])
            add(4, [.52,.83], [-.6,.2,.78])
            add(5, [.92], [.3,.85])
            add(6, [0.,.56,.88], [.27,.57,.9,1.25])
            add(7, [.66,.95], [.47,.91,1.4])
            add(8, [1.], [.26,.57,.81])
            add(9, [.65,.95], [.25,.56,.83])
            add(10, [1.], [1.])
    return np.asarray(rows)
_GRID = _grid()


def _prev(x):
    v = np.zeros_like(x)
    v[:,1:] = x[:,:-1]
    return v


def _raw(u, params, states, clear=False):
    """Vectorized evaluator. All states start at zero for each path."""
    a,d,op,p,s,parent,join,gain = params.T
    v = u[...,:1]*np.cos(a)+u[...,1:]*np.sin(a)
    if np.any(d==4) and not clear:
        v = np.where(d==4, v-_prev(v), v)
    for j,fn in ((1,np.abs),(2,np.square),(3,lambda x: np.maximum(0.,x))):
        if np.any(d==j):
            mask = d==j
            v[:,:,mask] = fn(v[:,:,mask])
    if np.any(join):
        ids = np.where(join!=0)[0]
        old = np.zeros_like(v[:,:,ids])
        if not clear:
            mem = _prev(np.stack(states,-1))
            old = mem[:,:,parent[ids].astype(int)]
        v[:,:,ids] = np.where(join[ids]==1, v[:,:,ids]+gain[ids]*old,
                              v[:,:,ids]*old)
    out = np.empty_like(v)
    for kind in np.unique(op):
        mask = np.flatnonzero(op==kind)
        x = v[:,:,mask]
        r,w = p[mask],s[mask]
        z = np.zeros_like(x)
        if kind==10:
            if not clear:z = _prev(x)
        else:
            a0 = a1 = h = 0.
            for t in range(x.shape[1]):
                c = x[:,t]
                y = a0*r+c
                if kind==1:y = np.clip(y,-w,w)
                elif kind==2:y = np.clip(a0,c-w,c+w)
                elif kind==3:y = np.maximum(a0*r,c)
                elif kind==4:y = 2*r*w*a0-r*r*a1+c
                elif kind==5:y = a0*r*np.exp(-w*abs(c))+c
                elif kind==6:
                    b = h*r+c
                    y = (b>np.where(a0,-.24*w,w)).astype(float)
                    if not clear:h = b
                elif kind==7:
                    b = h*r+c
                    y = (b>w).astype(float)
                    if not clear:h = np.where(y>0,0,b)
                elif kind==8:y = np.where(c>w,1.-a0,a0)
                elif kind==9:y = np.where(c>w,1.,a0*r)
                z[:,t] = np.clip(y,-6.,6.)
                if not clear:a1,a0 = a0,z[:,t]
        out[:,:,mask] = z
    return out


def _serialize(par):
    a,d,op,p,s,idx,j,g = par
    axis = [float(np.cos(a)),float(np.sin(a))]
    return dict(op=_OP[int(op)], drive=_DRIVE[int(d)], axis=axis, pole=float(p),
                width=float(s), parent=int(idx), join=_JOIN[int(j)], gain=float(g))


def _parameters(q):
    return np.array([np.arctan2(q["axis"][1],q["axis"][0]),_DRIVE.index(q["drive"]),
                     _OP.index(q["op"]),q["pole"],q["width"],q["parent"],
                     _JOIN.index(q["join"]),q["gain"]])


def topology(nodes):
    return [dict(op=q["op"],drive=q["drive"],axes=[j for j,a in enumerate(q["axis"]) if abs(a)>1e-9],
                 parent=q["parent"],join=q["join"],integrate=q["pole"]!=0)
            for q in nodes]


def stateful(nodes):
    return any(q["parent"]>=0 or q["drive"]=="difference" or q["pole"]!=0
               or q["op"] in ("delay","relay","play","toggle") for q in nodes)


def _block(s,u,style):
    if style=="load":
        return [s, s*u[...,0], s*u[...,1]]
    return [s, .62*abs(s), .45*s*abs(s)]


def features(nodes,u,clear=False):
    u = np.asarray(u,dtype=float)
    states,cols = [],[]
    for node in nodes:
        s = _raw(u,_parameters(node)[None],states,clear)[:,:,0]
        states.append(s)
        cols.extend(_block(s,u,node["style"]))
    return np.stack(cols,axis=-1) if cols else np.empty((*u.shape[:2],0))


def _scorer(x,t,u):
    # Partial out the same recurrent readout and all earlier state features.
    m = np.linalg.solve(x.T@x+.15*np.eye(x.shape[1]), x.T)
    res = t-x@(m@t)
    residuals = np.concatenate([res,res*u[:,0:1],res*u[:,1:2]],axis=1)
    def score(states):
        s = states.reshape(len(t),-1)
        explained = s.T@residuals
        norm = np.sum(s*s,axis=0)
        energy = np.maximum(0.,norm-np.sum((s.T@x).T*(m@s),axis=0))
        ordinary = np.sum(explained[:,:5]**2,axis=1)/(energy+.30)
        product = np.sum(explained[:,5:]**2,axis=1)/(.19*energy+.28*norm+.38)
        return ordinary+.56*product
    return score


def _refine(u,states,score,par,values,rng):
    # Coordinate jitter and truncation of the search population. Parameters
    # that would remove the defining memory of an atom are never proposed.
    keep = np.argsort(-values,kind="stable")[:22]
    elite = par[keep].copy()
    value = values[keep]
    for spread in (.22,.078,.026):
        q = np.repeat(elite,6,axis=0)
        a,p,s,g = rng.normal(size=(4,len(q)))*spread
        q[:,0] += a
        shift = np.isin(q[:,2],[0,1,3,4,5,6,7,9]) & (q[:,3]!=0.)
        q[shift,3] = np.clip(q[shift,3]+.75*p[shift],.09,.997)
        osc = q[:,2]==4
        q[osc,4] = np.clip(q[osc,4]+s[osc],-.975,.975)
        shift = np.isin(q[:,2],[1,2,5,6,7,8,9])
        q[shift,4] = np.clip(q[shift,4]+s[shift],.035,2.3)
        shift = q[:,6]==1
        q[shift,7] = np.sign(q[shift,7])*np.clip(abs(q[shift,7])+g[shift],.1,1.5)
        values = np.r_[value,score(_raw(u,q,states))]
        idx = np.argsort(-values,kind="stable")[:22]
        value,elite = values[idx], np.vstack([elite,q])[idx]
    return elite[0]


def propose(r,u,y):
    """Fit sparse programs with competing nonlinear updates from noisy paths."""
    u = np.asarray(u,dtype=float)
    v = np.asarray(y,dtype=float)-np.mean(r,axis=0)
    t = v.reshape(-1,5)
    flat = u.reshape(-1,2)
    base = np.column_stack([_prev(v).reshape(-1,5),np.ones(len(t)),flat])
    atoms = _raw(u,_GRID,[])
    rng = np.random.default_rng(211431)
    result = {}
    def search(allowed,depth,name,style):
        states,nodes,x = [],[],base
        for k in range(depth):
            score = _scorer(x,t,flat)
            values = score(atoms)
            values[~allowed] = -np.inf
            par = _GRID
            if states:
                # Condition selected drives on previous state. The same
                # recurrence may be gated or shifted by any previous node.
                seed = _GRID[np.argsort(-values,kind="stable")[:28]]
                extra = []
                for i in range(len(states)):
                    for what,g in ((1,-.58),(1,.58),(2,1.)):
                        a = seed.copy()
                        a[:,5:] = i,what,g
                        extra.append(a)
                q = np.vstack(extra)
                values = np.r_[values,score(_raw(u,q,states))*.975]
                par = np.vstack([par,q])
            best = _refine(u,states,score,par,values,rng)
            s = _raw(u,best[None],states)[:,:,0]
            states.append(s)
            nodes.append(dict(**_serialize(best),style=style))
            cols = _block(s,u,style)
            x = np.column_stack([x,*[c.ravel() for c in cols]])
            if k==1 and name=="mesh":result["pair"] = nodes.copy()
        result[name] = nodes
    search(np.ones(len(_GRID),bool),4,"mesh","load")
    search(_GRID[:,2]<=5,3,"flow","power")
    search((_GRID[:,2]>=6)&(_GRID[:,2]<=9),2,"event","load")
    return result
