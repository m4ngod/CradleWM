"""Save all forecasts before the clean scoring pass. No per-visit test truth."""
from protocol19 import *
from freeze19 import verify

POLICIES=('active','random','fixed','few','legacy')
def schedule(mode,k):
    # Externally imposed comparison budget only. All ordinary visits, even
    # the first two, have the same ceiling under the main policy.
    return ('uniform',12 if k<2 else 3) if mode=='few' else (mode,12)
def legacy_visit(agent,measure,seed):
    pool=next(trace_policy(seed))
    u=np.concatenate([PILOTS,pool[:9]])
    d,why,check=legacy.acquire(agent,measure,u,12,True)
    w,menu,added=agent.update(d)
    return d,w,menu,added,check,why

def replay_random(agent,case,dev,seed,events,coverage=False):
    # An independent counterfactual, using the same noise positions, n, and
    # pre-visit memory. No counterfactual observation updates the real learner.
    meter=Meter(dev,seed)
    r=meter(None)
    u=list(PILOTS[:case.n])
    for pool,event in zip(trace_policy(opaque(seed)),events):
        count=len(event['ids'])
        ids=choose(pool,np.asarray(u),np.zeros((1,len(pool),8,5)),[0.],count)[0] if coverage else list(range(count))
        u.extend(pool[ids])
    assert len(u)==case.n
    y=np.array([meter(z) for z in u])
    trial=Case(r,np.array(u),y)
    return select(trial.menu(agent.rows,agent.lex,True))

def jobs(root,kind):
    combos=[('h',g) for g in range(4)] if kind=='history' else [(c,g) for g in range(8) for c in 'abcd']
    return [(root,policy,c,g) for policy in POLICIES for c,g in combos]
def run(job):
    root,policy,c,g=job
    target=root/policy/(c+str(g))
    target.mkdir(exist_ok=False,parents=True)
    seq=stream(c,g)
    old=(policy=='legacy')
    agent=legacy.Agent() if old else Agent()
    extra=policy in ('active','few')
    predictions={};obs={};logs=[];states=[]
    hard=Agent('static');prior=legacy.Agent();ref=Reference()
    for k,(_,dev) in enumerate(seq):
        seed=seeds(c,g,k);meter=Meter(dev,seed)
        before=encode(agent.record())
        if old:case,w,opts,added,events,reason=legacy_visit(agent,meter,opaque(seed))
        else:case,w,opts,added,events,reason=experiment(agent,meter,opaque(seed),*schedule(policy,k))
        r,u,y=case.r,case.u,case.y
        assert meter.used==4+8*len(u)<=100
        check=digest([r,u,y])
        obs.update({str(k)+a:z for a,z in zip('ruy',(r,u,y))})
        packet=encode(agent.record())
        states.append(json.loads(packet))
        agent=(legacy.Agent if old else Agent).restore(packet)
        assert encode(agent.record())==packet
        arms={'cwm':w.m}
        log=dict(n=len(u),paid=meter.used,reason=reason,checks=events,before=digest(json.loads(before)),
                 after=digest(agent.record()),checksum=check,added=added,decision=info(w),model=w.m.record())
        if extra:
            ctrl=controls(opts,w)
            arms.update({name:q.m for name,q in ctrl.items()})
            no_language,_,_=hard.update(Case(r,u,y,False))
            assert no_language.m.op is None and not no_language.m.base.ex
            prev,_,_=prior.update(legacy.Case(r,u,y))
            arms.update(static=no_language.m,prev=prev.m)
            log['sysid']=ref.update(r,u,y)
            log['options']=[info(q) for q in opts]
            log['selected']={name:info(q) for name,q in ctrl.items()}
            swap=replay_random(Agent.restore(before),case,dev,seed,events) if events else w
            arms['matched']=swap.m
            cover=replay_random(Agent.restore(before),case,dev,seed,events,True) if events else w
            arms['coverage']=cover.m
            log['coverage']=info(cover)
            log['matched']=info(swap)
            log['static']=info(no_language)
            log['prev']=info(prev)
        assert digest([r,u,y])==check
        logs.append(log)
        for h in (8,32):
            t=test(c,g,k,h)
            out={name:m.rollout(t)[:,-1] for name,m in arms.items()}
            if extra:
                out['sysid']=ref.predict(t)
                out['syscold']=ref.cold(t)
                out['forget']=w.m.rollout(t,True)[:,-1]
                out['cut']=w.m.rollout(t,cut=True)[:,-1]
                erase=w.m.base
                if w.action=='tree':
                    erase=replace(erase,ex=[],E=np.zeros((0,5)))
                out['erase']=erase.rollout(t)[:,-1]
                if h==8:
                    # Save the complete candidate frontier for the challenge.
                    menu=np.stack([q.m.rollout(t)[:,-1] for q in opts])
                    assert np.isfinite(menu).all()
                    predictions[str(k)+'_menu']=menu
            assert all(np.isfinite(z).all() and z.shape==(128,5) for z in out.values())
            predictions.update({str(k)+'_'+name+str(h):z for name,z in out.items()})
    for name,records in [('memory',states),('log',logs)]:
        with (target/(name+'.jsonl')).open('x',encoding='utf8',newline='\n') as f:
            for s in records:f.write(encode(s)+'\n')
    np.savez(target/'obs.npz',**obs)
    np.savez(target/'pred.npz',**predictions)
    return str(target)
def launch(root,kind,workers,subset=POLICIES):
    root.mkdir(exist_ok=False,parents=True)
    start=time.time()
    work=[x for x in jobs(root,kind) if x[1] in subset]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run,j):j for j in work}
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            if i%8==0 or i==len(work):print(i,len(work),round(time.time()-start,2),flush=True)

if __name__=='__main__':
    folder,kind,workers=sys.argv[1:]
    assert kind in ('history','new')
    verify(kind=='new')
    launch(Path(folder).resolve(),kind,int(workers))
    verify(kind=='new')

