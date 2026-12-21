"""Stage 21B. Learn and seal predictions before any evaluation on the new suite."""
from agentb import *
from lockb import freeze
PANELS='ijkl'
REPS=3
def sequence(c,g):
    w=importlib.import_module('worlds.panel_'+c).make(g)
    assert len(w)==5
    order=[0,1,2,*np.random.default_rng([211500,ord(c),g]).permutation([3,4])]
    return [('ACDRN'[i],w[i]) for i in order]
def probes(c,g,rep,k,h):
    return np.random.default_rng([211502,ord(c),g,rep,k,h]).uniform(-1.,1.,(512,h,2))
def jobs(root,codes=PANELS):
    return [(root,c,g,r) for g in range(8) for c in codes for r in range(REPS)]
def manifest(root,codes=PANELS):
    return {p.relative_to(root).as_posix():sha(p) for _,c,g,r in jobs(root,codes)
            for p in (root/(c+str(g)+'_'+str(r))/s for s in ['log.jsonl','paid.npz','pred.npz'])}

def play(device,c,g,rep,k,active,shadow):
    rng=np.random.default_rng([211501,ord(c),g,rep,k])
    short=k>=3
    size=3 if short else 9
    u=rng.uniform(-1.,1.,(size,8,2))
    pool=rng.uniform(-1.,1.,(64,8,2))
    r=device(np.empty((4,0,2)))+rng.normal(0,.06,(4,5))
    def observe(x):
        return np.stack([device(x[:,:j]) for j in range(1,9)],axis=1)
    y=observe(u)+rng.normal(0,.06,(size,8,5))
    noise=rng.normal(0,.06,(3,8,5))
    items,legacy=active.offer(r,u,y)
    deny=[z for z in items if not z.saved]
    rnd=[0,1,2]
    ids={'main':choose_paths(items,r,u,y,pool) if short else rnd}
    if short:
        ids.update(random=rnd,coverage=coverage(u,pool),independent=choose_paths(deny,r,u,y,pool))
    logs={};paid=dict(r=r,u=u,y=y,pool=pool)
    names={}
    for mode,ix in ids.items():
        assert len(ix)==len(set(ix))==3 and min(ix)>=0 and max(ix)<64
        x=pool[ix];target=observe(x)+noise
        paid[mode]=target
        group=deny if mode=='independent' else items
        values=rank(group,x,target)
        names[mode]=select(group,values)
        logs[mode]=dict(ids=ix,scores=values)
        if mode!='independent':
            names['no_'+mode]=select(deny,values)
    values=logs['main']['scores']
    choices=lambda keep:select([q for q in items if keep(q)],values)
    names.update(cold=choices(lambda q:not q.saved and q.kind!='legacy'),
                 nobank=choices(lambda q:q.kind!='bank'),
                 nocreate=choices(lambda q:not q.fresh))
    selected=names['main']
    is_new=active.update(items,selected)
    source=[q for q in items if q.src==1]
    if source:names['force_c']=select(source,values)
    ctrl={tag:q.m for tag,q in names.items()}
    extended_u=np.concatenate([u,pool[ids['main']]],0)
    extended_y=np.concatenate([y,paid['main']],0)
    w,full_opts,more,_=shadow.update(r,extended_u,extended_y)
    ctrl.update(stage21=w,sysfull=identify(extended_u,extended_y,r))
    ctrl.update({'full_'+a:m for a,m in fixed_set(r,extended_u,extended_y).items()})
    if selected.op:
        ctrl['clear'],ctrl['instant']=without_state(selected.m,r,u,y)
    else:ctrl['clear']=ctrl['instant']=selected.m
    if source:ctrl['force_clear']=without_state(names['force_c'].m,r,u,y)[0]
    desc=[q.desc() for q in items]
    log=dict(index=k,paid=key(paid),trials=logs,choices={a:q.name for a,q in names.items()},
          items=desc,selected=selected.desc(),novel=is_new,
          memory=[(i,key(op)) for i,op in active.library],previous=w.data(),
          previous_set=[q.data() for q in full_opts],legacy_n=[len(legacy),len(more)])
    if selected.op:
        log['selected_fit']=selected.m.__dict__
    else:log['selected_model_class']=type(selected.m).__name__
    arrays={}
    for h in [8,32]:
        test=probes(c,g,rep,k,h)
        for name,model in ctrl.items():
            arrays[name+str(h)]=model.rollout(test)[:,-1]
        if h==8:
            arrays['menu']=np.stack([q.m.rollout(test)[:,-1] for q in items])
            if k==1:
                arrays['old']=np.stack([q.m.rollout(test)[:,-1] for q in legacy+more])
                arrays['shadow']=np.stack([q.rollout(test)[:,-1] for q in full_opts])
            if selected.op:
                m=selected.m
                if isinstance(m,Linear):
                    a=signal(m.nodes,test.reshape(-1,1,2),m.style)
                    b=signal(m.nodes,test,m.style,True)
                    np.testing.assert_allclose(a.reshape(b.shape),b,atol=1e-10,rtol=0)
                else:
                    a=execute(m.nodes,test.reshape(-1,1,2))[0]
                    b=execute(reset_nodes(m.nodes),test,True)[0]
                    for v,z in zip(a,b):np.testing.assert_allclose(v.reshape(z.shape),z,atol=1e-9,rtol=0)
    assert all(np.isfinite(p).all() for p in arrays.values())
    return log,paid,arrays

def run(job):
    root,c,g,rep=job
    folder=root/(c+str(g)+'_'+str(rep));folder.mkdir(exist_ok=False)
    agent=Memory();old21=prev.Agent()
    logs=[];observations={};forecasts={}
    for k,(_,f) in enumerate(sequence(c,g)):
        log,paid,arrays=play(f,c,g,rep,k,agent,old21)
        logs.append(log)
        observations.update({str(k)+'_'+a:v for a,v in paid.items()})
        forecasts.update({str(k)+'_'+a:v for a,v in arrays.items()})
    (folder/'log.jsonl').write_text(''.join(dump(log)+'\n' for log in logs),encoding='utf8',newline='\n')
    np.savez(folder/'pred.npz',**forecasts);np.savez(folder/'paid.npz',**observations)
    return folder.name
def launch(root,n,func=run,codes=PANELS):
    stamp=freeze()
    root.mkdir(exist_ok=False)
    start=time.time()
    with ProcessPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(func,jobs(root,codes)),1):
            if i%12==0:print('complete',i,'seconds',round(time.time()-start,2),flush=True)
    digests=manifest(root,codes)
    assert len(digests)==3*len(jobs(root,codes)) and stamp==freeze()
    (root/'forecasts.lock').write_text(dump(digests),encoding='utf8')
    print('sealed',sha(root/'forecasts.lock'))
if __name__=='__main__':launch(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
