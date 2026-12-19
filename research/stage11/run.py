"""The simulator is imported by the evaluator only. Use python -B run.py check|dev|run|analyze."""
from pathlib import Path
import os,sys,hashlib,json,csv,time
P=Path(__file__).resolve().parent
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(P/'tmp')
(P/'tmp').mkdir(exist_ok=True)
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import controller11 as learner, scoring
from controller11 import hasharray,zero
import invent,houdini
def dump(a):
    def encode(x):
        if isinstance(x,(np.generic,np.ndarray)):return x.tolist()
        raise TypeError(type(x))
    return json.dumps(a,allow_nan=False,ensure_ascii=False,default=encode)
def digest(files):
    return {p.relative_to(P).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
def locktree(d):
    return [p for p in (P/d).rglob('*') if p.is_file() and '__pycache__' not in str(p)]
def inputs():
    return digest([P/s for s in ('run.py','controller11.py','invent.py','PLAN.md','design.json')]+
                  sum([locktree(k) for k in ('incumbent','legacy','houdini','scoring')],[]))
def validate(with_exam=True):
    if not __debug__:raise RuntimeError('keep assertions on')
    assert inputs()==json.loads((P/'lock.json').read_text('utf8'))['files']
    if with_exam:assert digest(locktree('exam'))==json.loads((P/'exam.lock').read_text('utf8'))['files']
def control(fn,sensor,r):
    h,choices,goal=r;pos=np.zeros(8)
    for t,b in enumerate(choices):
        prev=np.broadcast_to(h[:,None,3:],(8,16,5,3))
        first=np.concatenate((prev,b[:,:,0]),2)
        def predict(X):return fn(X.reshape(-1,8,3)).reshape(8,16)
        e=pos[:,None]+predict(first)-goal[:,None]
        if t<5:
            second=np.concatenate((first[:,:,3:],b[:,:,1]),2)
            loss=.33*abs(e)+abs(e+predict(second))
        else:loss=abs(e)
        h=first[np.arange(8),np.argmin(loss,1)]
        pos+=sensor(h)
    return float(np.mean(abs(pos-goal)<=1))
def h_active(pool,ask):
    # External active wrapper; no CWM feature or label is used.
    ids=list(range(24));y=[ask(i) for i in ids]
    models=[];x=pool[ids];Y=np.array(y)
    for j in range(3):
        keep=np.arange(24)%3!=j
        models.append(houdini.fit(x[keep],Y[keep]).predict(pool))
    v=np.var(models,0);v=v/(1.e-8+v.mean())
    sq=((pool[:,None]-pool[None])**2).sum((2,3))
    for j in range(24):
        d=sq[:,ids].min(1);score=d/(d.mean()+1.e-8)+(.32 if j%3 else 0.)*v
        score[ids]=-np.inf
        idx=int(score.argmax());ids.append(idx);y.append(ask(idx))
    return ids,np.array(y)
def evaluate(sensor,g,j,role,policy,source=None,other=None):
    active=policy=='active'
    rng=np.random.default_rng([11734016,g,j,int(role=='target')])
    X=rng.uniform(-1.,1.,(464,8,3))
    pool=X[:192];rx=X[192:208]
    noise=rng.normal(0,.35*np.sqrt(2),208)
    seen=[]
    def observe(i):
        i=int(i)
        assert 0<=i<192 and i not in seen and len(seen)<48
        seen.append(i)
        return float(sensor(pool[i:i+1])[0]+noise[i])
    t=time.perf_counter()
    ids,y=learner.cold_plan(pool.copy(),observe,active)
    ta=time.perf_counter()-t
    assert seen==ids and len(seen)==48
    review=learner.prepare(pool[ids],y,rx.copy(),source,other,active)
    if active:
        seen=[];t=time.perf_counter()
        hi,hy=h_active(pool.copy(),observe)
        assert hi==seen and len(hi)==48
        ha=houdini.fit(pool[hi],hy)
        ha_pending=ha.predict(rx)
        extra=time.perf_counter()-t
    ry=sensor(rx)+noise[192:208]
    methods,aux,memory=review(ry)
    if active:
        keep=learner.incumbent.duel(ha_pending,np.zeros(16),ry)
        methods['h_own']=(ha.predict if keep else zero,keep,0,extra)
        ok=learner.incumbent.duel(np.asarray(aux['review_predictions']['cwm']),np.zeros(16),ry)
        methods['c_own']=(methods['cwm'][0] if ok and aux['won']['cwm'] else zero,False,0,ta+methods['cwm'][3])
        # Compute zero-reviewed CWM directly via the frozen rule or incumbent.
        if ok:
            if aux['gate']['propose']:c= invent.Rule.load(aux['graph']).predict
            elif aux['base_nonzero']:c=methods['old'][0]
            else:raise AssertionError('inconsistent old review')
            methods['c_own']=(c,True,0,ta+methods['cwm'][3])
        aux['h_own']=dict(ids=hi,model=ha.export(),review_prediction=ha_pending.tolist())
    tx=X[208:];truth=sensor(tx)
    assert truth.shape==(256,) and np.isfinite(truth).all()
    assert np.allclose(y,sensor(pool[ids])+noise[ids],atol=1.e-10,rtol=0)
    history=rng.uniform(-1,1,(8,8,3))
    proposals=rng.uniform(-1,1,(6,8,16,2,3,3))
    trajectories=(history,proposals,np.tile([-6.,6.],4))
    rows=[];cache={};deploy={}
    for k,(fn,accept,new,seconds) in methods.items():
        if id(fn) not in cache:cache[id(fn)]=fn(tx)
        pred=cache[id(fn)]
        assert pred.shape==truth.shape and np.isfinite(pred).all()
        score=-1.
        if not active and k in ('old','cwm','houdini','reuse','h_reuse','kernel','scratch'):
            if id(fn) not in deploy:deploy[id(fn)]=control(fn,sensor,trajectories)
            score=deploy[id(fn)]
        v=pred-truth
        rows.append(dict(group=g,role=role,policy=policy,arm=k,mae=float(abs(v).mean()),
              hit=int(np.linalg.norm(v)<=.2*np.linalg.norm(truth)),accept=int(accept),
              control=score,seconds=seconds,new=int(new),prediction=hasharray(pred)))
    aux.update(ids=ids,x_digest=hasharray(X),observations=y.tolist(),acquisition_seconds=ta,
               test_truth=hasharray(truth),test_rms=float(np.sqrt(np.mean(truth**2))))
    return rows,aux,memory
def group(g):
    validate()
    from exam import make
    pairs=make(g)
    assert len(pairs)==8 and [p[1] for p in pairs]==['familiar']*2+['recombine']*2+['joint']*2+['null','hidden']
    allrows=[];logs=[];mem=[]
    for role in ['source','target']:
        for j,(family,kind,src,dst) in enumerate(pairs):
            for policy in ['shared','active']:
                args=() if role=='source' or policy=='active' else (mem[j],mem[(j+1)%6 if j<6 else 13-j])
                rows,aux,m=evaluate(src if role=='source' else dst,g,j,role,policy,*args)
                if role=='source' and policy=='shared':mem.append(m)
                logs.append(dict(group=g,family=family,kind=kind,role=role,policy=policy,**aux))
                for r in rows:r.update(family=family,kind=kind)
                allrows.extend(rows)
    path=P/'private'/f'group{g:02d}.json'
    path.with_suffix('.part').write_text(dump(dict(rows=allrows,logs=logs)),encoding='utf8')
    path.with_suffix('.part').replace(path)
    return g
def aggregate():
    validate()
    out=P/'results';out.mkdir(exist_ok=True)
    rows=[];logs=[]
    for g in range(16):
        z=json.loads((P/'private'/f'group{g:02d}.json').read_text('utf8'))
        rows.extend(z['rows']);logs.extend(z['logs'])
    result=scoring.analyze(rows,out)
    with (out/'objects.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Rows',len(rows),'objects x policies',len(logs))
    print((out/'primary.csv').read_text('utf8'))
def dev():
    def src(x):return 7.*(np.diff(x[:,:,0],axis=1)*np.diff(x[:,:,2],axis=1)).mean(1)
    def dst(x):return 2.*src(x)+.35
    r,l,m=evaluate(src,0,0,'source','shared')
    r2,l2,_=evaluate(dst,0,0,'target','shared',m,(None,None,None))
    r3,l3,_=evaluate(src,0,0,'source','active')
    dump([r,l,r2,l2,r3,l3])
    print('development',l['graph']['programs'],l['deposited'],l2['reuse']['available'],
          len(r),len(r2),len(r3))
    print([(q['arm'],round(q['mae'],3)) for q in r])
if __name__=='__main__':
    op=sys.argv[1]
    if op=='dev':dev()
    elif op=='check':
        validate((P/'exam.lock').exists());print('Verified',len(inputs()),'frozen files')
    elif op=='run':
        validate();(P/'private').mkdir(exist_ok=True)
        start=time.perf_counter()
        todo=[g for g in range(16) if not (P/'private'/f'group{g:02d}.json').exists()]
        with ProcessPoolExecutor(max_workers=int(sys.argv[2]) if len(sys.argv)>2 else 12) as ex:
            for task in as_completed([ex.submit(group,g) for g in todo]):
                print('complete group',task.result(),round(time.perf_counter()-start,1),flush=True)
        aggregate()
    elif op=='analyze':aggregate()
    else:raise ValueError(op)


