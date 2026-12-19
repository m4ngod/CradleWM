"""Build a candidate, test it on new observations and export its callable shape."""
from runtime import np,legacy,check_prefix,finish,duel,acquire,expose
from growth import Curve,Proposal,select,trace
import rival
def export_shape(proposal):
    # If the whole learned response factors as mean_t h(x_t), return h.
    # Probe the fitted model, never the environment. Otherwise retain the local F.
    grid=np.linspace(-2.,2.,513)
    probes=np.random.default_rng(3049851).uniform(-1.,1.,(48,8,3))
    y=proposal(probes)
    if np.std(y)>1.e-5:
        for i in range(3):
            x=np.zeros((probes.shape[0]*8,8,3))
            x[:,:,i]=probes[:,:,i].reshape(-1,1)
            scores=proposal(x).reshape(-1,8).mean(1)
            if np.linalg.norm(scores-y)<1.e-7*np.linalg.norm(y-y.mean()):
                v=np.zeros((len(grid),8,3));v[:,:,i]=grid[:,None]
                return Curve(1.,0,0.,proposal(v).tolist()),i
    return Curve(1.,0,0.,proposal.curve(grid).tolist()),-1

def learn(pool,measure,rx,read,n=48,curves=None,actions=None):
    if actions is None:ids,y=acquire(pool,measure,n)
    else:ids=list(actions);y=np.array([measure(i) for i in ids])
    assert len(ids)==len(set(ids))==n and list(ids[:8])==list(range(8))
    trigger,key,error=check_prefix(pool,ids,y)
    base,extra=legacy(pool,ids,y)
    c=trace(pool[ids])
    # Research controls are computed off-policy even if the alarm stays silent.
    models=select(c,y,curves or [])
    gp=rival.fit(pool[ids],y)
    rc=trace(rx)
    pending={k:f.call(rc) for k,f in models.items()}
    gp_pred=gp(rx)
    inc,held=finish(base,extra,rx,read)
    before=inc(rx)
    pred={'v9':inc,'gp_raw':gp}
    used={}
    for k,f in {**models,'gp':gp,'force':models['grow']}.items():
        p=gp_pred if k=='gp' else pending['grow' if k=='force' else k]
        approved=(trigger or k in ('force','gp')) and duel(p,before,held)
        used[k]=int(approved);pred[k]=f if approved else inc
    if curves is not None:
        for name in ('memory','miswired'):
            # Only a frozen, anonymous intervention on top of full cold learning.
            win=trigger and name in pending and duel(pending[name],pred['grow'](rx),held)
            used[name]=int(win)
            pred[name]=models[name] if win else pred['grow']
    return pred,dict(ids=ids,trigger=int(trigger),diagnostic=key,rms=error,used=used,
          grow=models['grow'].export(),site=c.info[models['grow'].site],
          memory=models['memory'].export() if 'memory' in models else None)
def run(d,n=48,curves=None,actions=None):
    pool,measure,rx,read,seen,done=expose(d,n)
    preds,meta=learn(pool,measure,rx,read,n,curves,actions)
    assert seen==meta['ids'] and done
    return preds,meta
def scores(d,preds,meta):
    X=d['x'][208:];truth=d['y'][208:];cases=[]
    ctx=trace(X)
    cache={}
    for k,f in preds.items():
        if id(f) not in cache:cache[id(f)]=f.call(ctx) if isinstance(f,Proposal) else f(X)
        v=cache[id(f)]
        assert v.shape==(304,) and np.isfinite(v).all()
        e=v-truth
        cases.append(dict(arm=k,mae=float(abs(e[:256]).mean()),shift=float(abs(e[256:]).mean()),
          accepted=meta['used'].get(k,0),recovery=int(np.linalg.norm(e[:256])<=.2*np.linalg.norm(truth[:256]))
             if np.any(truth) else -1))
    return cases
