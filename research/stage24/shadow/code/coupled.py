"""Joint search for a two-dimensional nonlinear command-driven state.

The search fits both coordinates in every trial. A shared quadratic observation
basis is eliminated analytically, so the stored state is independent of that
readout. Cross feedback, when present, always uses the previous time step.
"""
import numpy as np

# type, rotation, relative angular offset, widths, retention, response, cross feedback
_OPS = ('play','softplay','storage','smooth_storage')
def _grid():
    rows=[]
    for a in np.arange(8)*np.pi/16:
        for w in (.12,.32,.55,.78):
            for v in (.12,.32,.55,.78):
                rows.append([0,a,0.,w,v,1.,1.,1.,1.,0.,0.])
                rows.append([0,a,0.,w,v,.89,.89,.66,.66,0.,0.])
                rows.append([1,a,0.,w,v,.97,.97,.84,.84,0.,0.])
            for h in (.22,-.22):
                rows.append([0,a,0.,w,w,.97,.97,.9,.9,h,-h])
                rows.append([0,a,0.,w,w,.97,.97,.9,.9,h,h])
            for pole in (.48,.89):
                for mode in (2,3):
                    rows.append([mode,a,0.,w*2,w*2,pole,pole,1.,1.,0.,0.])
    return np.array(rows)


_GRID = _grid()


def _update(mode,x,h,p,w,b):
    if mode<2:
        d = x-p*h
        if mode==0:
            change = d-np.clip(d,-w,w)
        else:
            # A smooth approximation of two opposed positive-part functions.
            change = d+.5*(np.sqrt((d-w)**2+.0064)-np.sqrt((d+w)**2+.0064))
        return p*h+b*change
    level = p*h+x
    if mode==2:
        return np.clip(level,-w,w)
    return w*np.tanh(level/w)


def _run(u,params,clear=False):
    # No simulator or measurement values enter this routine.
    x,y=u[:,:,0:1],u[:,:,1:]
    z=np.empty((len(params),len(u),u.shape[1],2))
    for mode in range(len(_OPS)):
        ix=np.flatnonzero(params[:,0]==mode)
        if not len(ix):continue
        q=params[ix].T
        _,theta,skew,w0,w1,p0,p1,b0,b1,g0,g1=q
        f=x*np.cos(theta)+y*np.sin(theta)
        g=y*np.cos(theta+skew)-x*np.sin(theta+skew)
        a=b=0.
        for t in range(u.shape[1]):
            left=_update(mode,f[:,t]+g0*b,a,p0,w0,b0)
            right=_update(mode,g[:,t]+g1*a,b,p1,w1,b1)
            z[ix,:,t,0]=left.T
            z[ix,:,t,1]=right.T
            if not clear:a,b=left,right
    return z


def _design(z):
    a,b=z[...,0],z[...,1]
    return np.stack([a,b,a*a,b*b,a*b],axis=-1)


def _score_function(r,u,y):
    # Variable projection with identical columns for every candidate. Teacher
    # forcing is used here only to rank candidate updates on the fitting set.
    v=y-np.mean(r,axis=0)
    prev=np.zeros_like(v)
    prev[:,1:]=v[:,:-1]
    t=v.reshape(-1,5)
    x=np.column_stack((np.ones(len(t)),u.reshape(-1,2),prev.reshape(-1,5)))
    penalty=np.array([.025,.05,.05]+[.28]*5)
    inverse=np.linalg.solve(x.T@x+np.diag(penalty),x.T)
    residual=t-x@(inverse@t)
    ridge=.042*np.eye(5)
    def score(q):
        f=_design(_run(u,q)).reshape(len(q),len(t),5)
        tr=f.swapaxes(1,2)
        rhs=tr@residual
        gram=tr@f-(tr@x)@(inverse@f)
        beta=np.linalg.solve(gram+ridge,rhs)
        return np.sum(rhs*beta,axis=(1,2))
    return score


def _model(q):
    op,angle,skew,w0,w1,p0,p1,b0,b1,k0,k1=q.tolist()
    return [dict(op=_OPS[int(op)],angle=angle,skew=skew,width=[w0,w1],
                 retention=[p0,p1],response=[b0,b1],cross=[k0,k1])]


def _pack(nodes):
    node,=nodes
    return np.array([[_OPS.index(node['op']),node['angle'],node['skew'],
                      *node['width'],*node['retention'],*node['response'],*node['cross']]])


def features(nodes,u,clear=False):
    return _design(_run(np.asarray(u,dtype=float),_pack(nodes),clear)[0])


def topology(nodes):
    node,=nodes
    angles=[node['angle'],node['angle']+node['skew']+np.pi/2]
    return [dict(op=node['op'],axes=[[i for i,c in enumerate((np.cos(a),np.sin(a)))
                 if abs(c)>1e-9] for a in angles],
                 cross=[bool(k) for k in node['cross']],leaky=[p!=1 for p in node['retention']])]


def stateful(nodes):
    return True


def propose(r,u,y):
    """Return a single fitted update, without sensor or readout parameters."""
    score=_score_function(np.asarray(r,float),np.asarray(u,float),np.asarray(y,float))
    rng=np.random.default_rng(215840)
    q=_GRID
    values=score(q)
    for spread in (.18,.1,.055,.029,.015,.008):
        keep=np.argsort(-values,kind='stable')[:20]
        elite=q[keep]
        trial=np.repeat(elite,10,axis=0)
        noise=rng.normal(size=(len(trial),10))*spread
        # Retain proposals with zero feedback, exactly orthogonal axes, or
        # fixed retention so that a simple optimum need not add new edges.
        mask=np.arange(len(trial))%10
        trial[:,1]+=noise[:,0]
        change=mask>=6
        trial[change,2]=np.clip(trial[change,2]+noise[change,1],-.65,.65)
        trial[:,3:5]=np.clip(trial[:,3:5]+noise[:,2:4],.025,2.2)
        change=mask>=2
        trial[change,5:7]=np.clip(trial[change,5:7]+.65*noise[change,4:6],.10,1.)
        change=(mask>=2)&(trial[:,0]<2)
        trial[change,7:9]=np.clip(trial[change,7:9]+noise[change,6:8],.16,1.)
        change=(mask%2==1)
        trial[change,9:]=np.clip(trial[change,9:]+noise[change,8:],-.57,.57)
        q=np.concatenate([elite,trial])
        values=np.concatenate([values[keep],score(trial)])
    return _model(q[values.argmax()])
