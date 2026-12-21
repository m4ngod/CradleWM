"""Only the harness knows the encounter order; no clean evaluation here."""
from base20 import *
from freeze20 import check
from learner20 import CradleWM,Choice,Bridge,interface,phi
from independent import fit as independent
import importlib
NAMES=('a','b','c','d','ab','cd','return','partial','novel')
CONDITIONS={'three':(3,0),'six':(6,0),'replica':(3,1)}
PAIR=('bridge','wire','raw')
def curriculum(c,g):
    # World format: four sources, two hybrids, a repeat of g % 4,
    # a receiver-only match to source 2, then an unrelated device.
    devices=importlib.import_module('worlds.fresh_'+c).make(g)
    assert len(devices)==9
    rng=sd([202067,ord(c),g])
    ids=[*rng.permutation(4),*rng.permutation(5)+4]
    return [(NAMES[i],devices[i]) for i in ids]
def probes(c,g,k,rep,h):
    return sd([200922,ord(c),g,k,rep,h]).uniform(-1,1,(512,h,2))
def audit(a,r,u,y,role,sources):
    # Oracle diagnostics run after all decisions in the stream. The returned
    # counterfactual predictors cannot be added to the source bank.
    i,j=sources
    actual=[v for v in a.pairs if v.src==(i,j)]
    t={v.name:v for v in actual}
    assert len(t)==3
    wrong=next(v for v in a.pairs if v.src==(j,i) and v.name=='bridge')
    rx=next(v for v in a.single if v.src==(i,) and v.name=='full')
    tx=next(v for v in a.single if v.src==(j,) and v.name=='drive_only')
    rank2=next(v for v in a.single if v.src==(i,) and v.name=='linear')
    assert [m.fingerprint() for m in a.previous]==a.inputs
    m1,m2=[next(m for m in a.previous if m.id==idx) for idx in (i,j)]
    assert np.array_equal(m1.h,t['bridge'].model.h) and np.array_equal(m2.f,t['bridge'].model.f)
    # Test invariance to independent latent orthogonal basis changes.
    U=np.array([[.6,-.8],[.8,.6]]); V=np.array([[0.,1.],[1.,0.]])
    x=lag(phi(u),8).reshape(-1,8,9)
    zero=r.mean(0);D=t['bridge'].model
    hh=(V.T@D.h.reshape(2,-1)).reshape(D.h.shape)
    alt,rr=interface(x,y-zero,zero,D.f@U,hh,
                     [(np.arange(len(u))%3!=k,np.arange(len(u))%3==k) for k in range(3)])
    assert abs(rr-t['bridge'].risk)<1e-9
    q=sd(200021).uniform(-1,1,(32,32,2))
    diff=float(abs(alt.rollout(q)-D.rollout(q)).max())
    assert diff<1.e-8
    return dict(ideal=t['bridge'],uncalibrated=t['raw'],linked=t['wire'],reversed=wrong,
                receiver=rx,driver=tx,linear=rank2),diff
def jobs(root):
    return [(str(root),q,c,g) for g in range(8) for c in 'efgh' for q in CONDITIONS]
def run(job):
    root,q,c,g=job
    n,rep=CONDITIONS[q]
    stream=curriculum(c,g)
    path=Path(root)/q/(c+str(g));path.mkdir(parents=True,exist_ok=False)
    learner=CradleWM()
    obs={};stored=[];logs=[]
    from types import SimpleNamespace
    for k,(_,dev) in enumerate(stream):
        r,u,y=measure(dev,[200538,ord(c),g,k,rep],12 if k<4 else n)
        assert np.isfinite(y).all() and np.max(abs(u))<=1
        for l,z in zip('ruy',(r,u,y)):
            z.setflags(write=False);obs[str(k)+l]=z
        chosen=learner.learn(r,u,y)
        prev=learner.previous
        assert len(prev)==min(k,8)
        menu=learner.single+learner.pairs
        assert len(learner.pairs)==3*k*(k-1)
        if chosen.name in PAIR:
            i,j=chosen.src
            assert i!=j and 0<=i<k and 0<=j<k
            if chosen.name=='bridge':
                assert np.array_equal(chosen.model.f,prev[j].f) and np.array_equal(chosen.model.h,prev[i].h)
        record=dict(visit=k,n=len(u),obs=digest([r,u,y]),inputs=learner.inputs,
                    stored=learner.bank[-1].fingerprint(),stage19_action=learner.mode,
                    chosen=chosen.meta(),menu=[v.meta() for v in menu],
                    controls={a:b.meta() for a,b in learner.ctrl.items()},
                    exclusions={str(i):v.meta() for i,v in learner.reject.items()})
        if chosen.name=='bridge':record['matrix']=chosen.model.link
        logs.append(record)
        if k>=4:
            arms=dict(cwm=chosen,**learner.ctrl)
            arms['sysid']=Choice('sysid',(),independent(u,y,r),0.)
            if chosen.name in PAIR:
                arms['drop_r'],arms['drop_d']=[learner.reject[i] for i in chosen.src]
            else:arms['drop_r']=arms['drop_d']=chosen
            stored.append((k,arms,SimpleNamespace(previous=prev,inputs=learner.inputs,
                            pairs=learner.pairs,single=learner.single)))
    # No more learning. No clean test responses computed in this program.
    assert len(stored)==5
    forecasts={}
    for k,arms,model in stored:
        role=stream[k][0]
        if role in ('ab','cd'):
            src=[next(i for i,(r,_) in enumerate(stream) if r==name) for name in role]
            aux,diff=audit(model,*[obs[str(k)+v] for v in 'ruy'],role,src)
            arms.update(aux)
            logs[k]['rotation_delta']=diff
        for h in [8,32]:
            u=probes(c,g,k,rep,h)
            cache={}
            for a,v in arms.items():
                if id(v.model) not in cache:
                    out=v.rollout(u)[:,-1].copy()
                    assert out.shape==(512,5) and np.isfinite(out).all()
                    cache[id(v.model)]=out
                forecasts[f'{k}_{a}_{h}']=cache[id(v.model)]
    (path/'log.jsonl').write_text(''.join(encode(r)+'\n' for r in logs),encoding='utf8',newline='\n')
    np.savez(path/'obs.npz',**obs)
    np.savez(path/'pred.npz',**forecasts)
    return str(path)
def manifest(root):
    return {p.relative_to(root).as_posix():sha(p) for job in jobs(root)
            for p in [root/job[1]/(job[2]+str(job[3]))/nm for nm in ('log.jsonl','obs.npz','pred.npz')]}
def launch(root,workers):
    locks=check()
    root.mkdir(parents=True,exist_ok=False)
    start=time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,z in enumerate(pool.map(run,jobs(root)),1):
            if i%8==0:print(i,'/ 96, seconds',round(time.time()-start,1),flush=True)
    files=manifest(root)
    assert len(files)==288 and check()==locks
    (root/'forecasts.lock').write_text(encode(files),encoding='utf8')
    print('SEALED',sha(root/'forecasts.lock'))
if __name__=='__main__':launch(Path(sys.argv[1]).resolve(),int(sys.argv[2]))

