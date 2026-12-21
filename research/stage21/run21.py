"""Generate observations and forecasts, without evaluating test outcomes."""
from base21 import *
from learner21 import Agent,lookup,old,select_probes
from freeze21 import verify
from independent import fit as identify
from copy import deepcopy

def curriculum(c,g):
    systems=importlib.import_module('worlds.panel_'+c).make(g)
    last2=np.random.default_rng([219100,ord(c),g]).permutation([3,4])
    return [('ACDRN'[i],systems[i]) for i in (0,1,2,*last2)]

def probes(c,g,repeat,k,h):
    return np.random.default_rng([219102,ord(c),g,repeat,k,h]).uniform(-1,1,(512,h,2))
def acquire(f,seed,n,library,replays=False):
    rng=np.random.default_rng(seed)
    pilots=rng.uniform(-1,1,(min(6,n),8,2))
    pool=rng.uniform(-1,1,(64,8,2))
    last=rng.uniform(-1,1,(3,8,2))
    noise=rng.normal(0,.06,(4+8*n,5))
    r=f(np.empty((4,0,2)))+noise[:4]
    def observe(u,lo):
        a=4+8*lo
        return np.stack([f(u[:,:k]) for k in range(1,9)],axis=1)+noise[a:a+len(u)*8].reshape(len(u),8,5)
    y0=observe(pilots,0)
    if n==3:return {'active':(r,pilots,y0)},{}
    log=select_probes(r,pilots,y0,library,pool,3)
    confirmation=observe(last,9)
    data={}
    for arm in (('active','random','coverage') if replays else ('active',)):
        tests=pool[log[arm]]
        u=np.concatenate([pilots,tests,last])
        y=np.concatenate([y0,observe(tests,6),confirmation])
        assert len(u)==n
        data[arm]=(r,u,y)
    return data,log

def record(m):
    return m.record() if hasattr(m,'record') else m.__dict__

def reset_nodes(nodes):
    # Pure measurement intervention. Preserve the instantaneous abs(u) part
    # of each filtered-magnitude feature when removing its complete history.
    if nodes[0]['op']!='split':return nodes
    ans=deepcopy(nodes)
    w=np.array(ans[0]['coef'])
    for i in (9,15,21):w[3:5]+=.43*w[i:i+2]
    ans[0]['coef']=w.tolist()
    return ans

def run(job):
    root,c,g,rep=job
    agent=Agent()
    path=Path(root)/(c+str(g)+'_'+str(rep))
    path.mkdir(exist_ok=False,parents=True)
    obs={};projections={};events=[]
    for k,(_,f) in enumerate(curriculum(c,g)):
        seed=[219101,ord(c),g,rep,k]
        data,plan=acquire(f,seed,12 if k<3 else 3,agent.library,k==1)
        r,u,y=data['active']
        ctrls={}
        pre=key(agent.controller.record())
        if k==1:
            for branch in ['random','coverage']:
                alternative=deepcopy(agent)
                assert key(alternative.controller.record())==pre
                ctrl,_,_,clog=alternative.update(*data[branch])
                ctrls[branch]=ctrl
                plan[branch+'_choice']=clog['selected']
                obs[str(k)+branch+'u']=data[branch][1]
                obs[str(k)+branch+'y']=data[branch][2]
        for name,a in zip('ruy',(r,u,y)):obs[str(k)+name]=a
        w,opts,menu,log=agent.update(r,u,y)
        log.update(acquisition=plan,obs=key([r,u,y]),visit=k,before=pre,after=key(agent.controller.record()),
                   legacy=[dict(action=q.action,src=q.src,key=q.m.key()) for q in menu],
                   deployed=record(w.m))
        assert w is lookup(opts)
        ctrls.update(chosen=w,stage19=opts[0],sysid=identify(u,y,r),
                     nocreate=lookup([q for q in opts if q.action!='create']),
                     noreuse=lookup([q for q in opts if q.action!='reuse']),
                     created=lookup([q for q in opts if q.action=='create']))
        # From-scratch induction remains available even on short transfer visits.
        cold=old.select([q for q in menu if q.action in old.LOCAL])
        create=ctrls['created']
        ctrls['cold']=create if create.value<cold.score else cold.m
        if w.action!='legacy':
            reset=reset_nodes(w.m.nodes)
            ctrls['instant']=fit(r,u,y,reset,w.m.style,True)
            clean=deepcopy(w.m)
            clean.nodes=reset
            # Same available readouts for split whether created or reused.
            equal=[q for q in opts if q.action!='reuse' or q.m.nodes[0]['op']!='split'
                   or q.m.style in ('mode','base')]
            ctrls['matched']=lookup(equal)
            log['matched']=ctrls['matched'].data()
            log['op_hash']=key(w.m.nodes)
            log['shape']=topology(w.m.nodes)
            assert key(w.m.nodes)==key(log['candidates'][w.name.split('/')[0]])
        if k==1:
            log['legacy_count']=len(menu)
            log['option_names']=[q.name for q in opts]
            log['option_kinds']=[q.action for q in opts]
        for h in [8,32]:
            t=probes(c,g,rep,k,h)
            tag=f'{k}_'
            for label,m in ctrls.items():projections[tag+label+str(h)]=m.rollout(t)[:,-1].copy()
            if h==8:
                if w.action!='legacy':
                    projections[tag+'cut8']=w.m.rollout(t,cut=True)[:,-1].copy()
                    projections[tag+'clear8']=clean.rollout(t,clear=True)[:,-1].copy()
                    raw=execute(w.m.nodes,t.reshape(-1,1,2))[0]
                    erased=execute(reset,t,True)[0]
                    for a,b in zip(raw,erased):
                        np.testing.assert_allclose(a.reshape(b.shape),b,atol=1e-9,rtol=0)
                else:
                    for lbl in ['cut','clear','matched']:projections[tag+lbl+'8']=projections[tag+'chosen8']
                if k==1:
                    projections[tag+'oldmenu']=np.stack([q.m.rollout(t)[:,-1] for q in menu])
                    projections[tag+'newmenu']=np.stack([q.rollout(t)[:,-1] for q in opts])
        events.append(log)
    assert len(events)==5 and all(np.isfinite(x).all() for x in projections.values())
    np.savez(path/'obs.npz',**obs)
    np.savez(path/'pred.npz',**projections)
    (path/'log.jsonl').write_text(''.join(dump(v)+'\n' for v in events),encoding='utf8',newline='\n')
    return path.name

def jobs(root):return [(root,c,g,rep) for g in range(8) for c in 'efgh' for rep in (0,1)]
def manifest(root):
    return {p.relative_to(root).as_posix():sha(p) for _,c,g,rep in jobs(root) for p in
        [root/(c+str(g)+'_'+str(rep))/f for f in ['obs.npz','log.jsonl','pred.npz']]}
def launch(root,workers):
    locks=verify()
    root.mkdir(exist_ok=False)
    start=time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i,name in enumerate(pool.map(run,jobs(root)),1):
            if i%8==0:print('generated',i,'streams',round(time.time()-start,1),'s',flush=True)
    hashes=manifest(root)
    assert len(hashes)==192 and verify()==locks
    (root/'forecasts.lock').write_text(dump(hashes),encoding='utf8')
    print('sealed',sha(root/'forecasts.lock'))
if __name__=='__main__':launch(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
