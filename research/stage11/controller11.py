"""All methods have one shot at displacing the same frozen predictor.
The native multi-review branch is recorded separately. No test labels here.
"""
import numpy as np
import hashlib, time
import incumbent, invent, houdini

def zero(x):return np.zeros(len(x))
def hasharray(x):return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
def cold_plan(pool,observe,active):
    if active:return incumbent.acquire(pool,observe)
    ids=list(range(48))
    return ids,np.array([observe(i) for i in ids])
def cost(fn,*a):
    t=time.perf_counter()
    f=fn(*a)
    return f,time.perf_counter()-t
def prepare(x,y,rx,source=None,other=None,active=False):
    """All choices except a single reviewed decision are fixed here."""
    fit,to=cost(incumbent.fit,x,y)
    native=fit.stage(rx)
    (rule,info),ts=cost(invent.train,x,y,fit)
    graph=rule.predict
    m,th=cost(houdini.fit,x,y)
    net=m.predict
    assert np.allclose(graph(rx),invent.Rule.load(rule.export()).predict(rx))
    assert np.allclose(net(rx),houdini.restore(m.export()).predict(rx))
    base=fit.full
    choose=info['propose']
    nextfn=graph if choose else base
    f=dict(old=base,cwm=nextfn,scratch=graph,kernel=fit.kernel,houdini=net)
    elapsed=dict(old=to,cwm=to+ts,scratch=ts,kernel=to,houdini=th)
    aux=dict(old=fit.info,graph=rule.export(),gate=info,houdini=m.export())
    if not active:
        serial,tc=cost(invent.search,x,y,True)
        shuffled,tu=cost(invent.search,x,y,False,True)
        f.update(program=fit.program,serial=serial.predict,shuffle=shuffled.predict)
        elapsed.update(program=to,serial=tc,shuffle=tu)
        aux.update(serial=serial.export(),shuffle=shuffled.export())
        rewired,tw=cost(invent.fixed_structure,x,y,rule)
        f['rewired']=rewired.predict
        elapsed['rewired']=ts+tw
        aux['rewired']=rewired.export()
    flags=dict(cwm=choose)
    if source is not None:
        assert other is not None and not active
        for memory,name,oname,hname in [(source,'reuse','onlyreuse','h_reuse'),
                                         (other,'wrong','onlywrong','h_wrong')]:
            model,hm,code=memory
            # A slot may hold an approved standalone rule independently of deployment.
            st=time.perf_counter()
            lib=invent.Rule.load(model) if model is not None else None
            threshold=info['forecast_error'] if choose else info['rmse']
            candidate,win,loss=invent.adapt(x,y,threshold,lib)
            use=candidate.predict if candidate is not None else None
            f[name]=use if win else nextfn
            flags[name]=bool(win)
            f[oname]=use if use is not None else base
            flags[oname]=use is not None
            elapsed[name]=to+ts+time.perf_counter()-st
            elapsed[oname]=time.perf_counter()-st
            if hm is not None:
                net2,t=cost(houdini.fit,x,y,hm)
                f[hname]=net2.predict
            else:net2=m;t=th;f[hname]=net
            flags[hname]=bool(net2.reused)
            elapsed[hname]=t
            aux[name]=dict(available=lib is not None,propose=win,prefix_loss=loss,
                call=candidate.export() if candidate else None)
            aux[hname]=net2.export()
            branch='install' if name=='reuse' else 'install_wrong'
            if code is not None:
                module,seconds=cost(invent.install,x,y,code)
                f[branch]=module.predict
                flags[branch]=True
                aux[branch]=module.export()
                elapsed[branch]=seconds
            else:
                f[branch]=base
                flags[branch]=False
                elapsed[branch]=0.
                aux[branch]=None
    # Each proposal and the fallback are now evaluated on the 16 unlabelled histories.
    pending={k:fn(rx).copy() for k,fn in f.items()}
    assert all(v.shape==(16,) and np.isfinite(v).all() for v in pending.values())
    aux['review_predictions']={k:v.tolist() for k,v in pending.items()}
    def decide(ry):
        z=np.zeros(16)
        def accepted(k):return incumbent.duel(pending[k],z,ry)
        ok=accepted('old')
        b=pending['old'] if ok else z
        current=base if ok else zero
        wins={k:bool(incumbent.duel(p,b,ry)) for k,p in pending.items()}
        methods={}
        for k,func in f.items():
            chosen=func if wins[k] else current
            methods[k]=(chosen,chosen is not zero,int(wins[k] and flags.get(k,False)),elapsed[k])
        if not active:
            # Extra diagnostic scores. raw does not take the review or the fallback.
            a=native(ry)
            aux['native']=a['keys']
            methods['native']=(a['full'],a['keys']['full']!='keep',0,to)
            for name,src in [('raw_h','houdini'),('raw_s','scratch'),('raw_old','old'),('raw_k','kernel')]:
                methods[name]=(f[src],True,0,elapsed[src])
            for name,src in [('zero_h','houdini'),('zero_s','scratch'),('zero_c','cwm')]:
                keep=accepted(src)
                methods[name]=(f[src] if keep else zero,keep,0,elapsed[src])
        deposit=accepted('scratch'),accepted('houdini')
        aux.update(won=wins,base_nonzero=ok,deposited=list(deposit),review=ry.tolist())
        macro=invent.macro(rule) if wins['cwm'] and choose else None
        aux['deployed_instruction']=macro
        return methods,aux,(rule.export() if deposit[0] else None,m.export() if deposit[1] else None,macro)
    return decide

