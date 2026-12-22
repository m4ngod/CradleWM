"""Reproduce from this directory. Example: python -B run30.py all main 8"""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
import numpy as np
from pathlib import Path
import csv,json,sys,hashlib,time,importlib.util,subprocess
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from legacy import linear,solve,loss,pathset,pool
from learner import acquire,Rivals,SD,query,crossed,assess
from revision import originals,revise,nested_cv,local_cv,local_fit,Rule
from stats30 import REQUIRED
P=Path(__file__).resolve().parent
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'))
def fingerprint(s):return hashlib.sha256(s.encode()).hexdigest()
def seal(dst,base,files):
    with dst.open('x',encoding='utf8') as fh:json.dump({x.relative_to(base).as_posix():hashfile(x) for x in sorted(files)},fh,indent=1,sort_keys=True)
    print(dst.name,hashfile(dst),flush=True)
def check(lock,base):
    for f,h in json.loads(lock.read_text()).items():assert hashfile(base/f)==h,f
def verify(group):
    if (P/'protocol.lock').exists() or group=='main':check(P/'protocol.lock',P)
    if group=='main':check(P/'worlds.lock',P)
def jobs(g):return [(g,*u) for u in np.ndindex(*((6,12,6,3) if g=='main' else (3,8,4,3)))]
def name(job):return '_'.join(map(str,job[1:]))+'.npz'
def dest(g):return P/'runs'/g
@lru_cache(None)
def device(g,f):
    spec=importlib.util.spec_from_file_location('world'+g+str(f),P/('worlds' if g=='main' else 'dev')/f'd{f}.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.make
def draw(job):
    g,f,j,r,m=job;rep=r+(3201 if g=='main' else 1201)
    rng=np.random.default_rng([270611,f,j,rep])
    pools=crossed(np.stack([pool(rng,32)[:,0] for _ in range(4)]))
    noise=rng.normal(0.,SD,(4,2,8,5))
    return pathset((f,j,rep,m)),pools,noise
def select(parents,edits,early,early_obs,valid,valid_obs):
    """No receiver observations, labels or evaluation commands are visible at this point."""
    xx=np.concatenate((early,valid));yy=np.concatenate((early_obs,valid_obs))
    pred=np.stack([p.predict(xx.reshape(8,8,2)).reshape(4,2,8,5) for p in parents[:3]])
    diag,_,_,g,h,_=assess(xx,yy,pred)
    cost={}
    for c in list(parents)+list(edits.values()):
        err=c.predict(valid.reshape(4,8,2)).reshape(2,2,8,5)-valid_obs
        cost[c.name]=float(loss(err).mean())
    def compete(extra):
        return min([a for a in list(parents[:3])+extra if a.cl<=diag],key=lambda c:cost[c.name])
    picks=dict(freeze=compete([]),edit=compete([edits['edit_i'],edits['edit_h']]),
               refit=compete([edits['refit1'],edits['refit2']]),
               reselect=compete([edits['edit_i'],edits['reselect']]),
               prior=compete([parents[3]]))
    return picks,dict(diag=int(diag),level=float(g),history=float(h),cost=cost)
def learn(u,y,form,eta,observe,menu,eps):
    a,W,x,o,ix,wide=acquire(u,y,form,eta,observe)
    obj=Rivals(a,W,x,o,wide)
    B=originals(obj)
    choices,projections=query(obj,menu)
    policies=('active','random','full')
    probes={};decisions={};notes={};trace=dict(u=u,y=y,x=x,o=o,formation=ix)
    # All policy-specific queries precede the first measurement. No fitness data from the audit.
    for policy in policies:
        ix=choices[policy][:2]
        q=menu[np.arange(2),ix]
        v=observe(q.reshape(4,8,2)).reshape(2,2,8,5)+eps[:2]
        edits,history=revise(obj,W,x,o,q,v,B,policy=='active')
        probes[policy]=(edits,q,v)
        trace.update({policy+'_id':ix,policy+'_q':q,policy+'_v':v,policy+'_objective':history})
    valid=menu[2:,0]
    vy=observe(valid.reshape(4,8,2)).reshape(2,2,8,5)+eps[2:]
    trace.update(valid=valid,vy=vy)
    maps={};coefs={}
    def registry(k,r):
        maps[k]=r.map.record()
        coefs[k]=r.b.tolist()
    for p in B:registry(p.name,p)
    for policy in policies:
        edits,q,v=probes[policy]
        picks,note=select(B,edits,q,v,valid,vy)
        for k in ('freeze','edit','refit'):decisions[policy+'_'+k]=(picks[k],note['diag'])
        notes[policy]=note
        for k,r in edits.items():registry(policy+'_'+k,r)
        if policy=='active':
            for k in ('reselect','prior'):decisions['active_'+k]=(picks[k],note['diag'])
            for k,key in [('create','edit_h'),('instant','instant12'),('reset','reset')]:
                decisions['active_'+k]=(edits[key],-1)
            decisions['active_before']=(B[2],-1)
    # Separate comparator. First two observations are shared, the last two are its own.
    i=choices['active'];q=menu[np.arange(4),i]
    oy=np.concatenate((probes['active'][2],observe(q[2:].reshape(4,8,2)).reshape(2,2,8,5)+eps[2:]))
    d,k,_,*_=assess(q,oy,projections[:,np.arange(4),i])
    decisions['old4']=(B[k],int(d));trace.update(old_id=i,old_v=oy,old_q=q)
    decisions['local']=(B[0],-1)
    trace.update(notes=encode(notes),maps=encode(maps),coefs=encode(coefs),a=a)
    return decisions,trace,W
def offer(decisions,W,t,ty):
    out={};cache={}
    def evaluate(m):
        rec=encode(m.record())
        if rec not in cache:cache[rec]=(local_cv(m,t,ty),local_fit(m,t,ty))
        return cache[rec]
    base=decisions['local'][0]
    cv0,w0=evaluate(base.map)
    rebuild_cv,lmap=nested_cv(W,t,ty)
    decisions['local_rebuild']=(Rule('local_rebuild',2,lmap,base.a,np.zeros((12,5))),-1)
    assert set(decisions)==set(REQUIRED)
    for arm in REQUIRED:
        c,d=decisions[arm]
        local=arm=='local_rebuild'
        cv,w=(rebuild_cv,local_fit(c.map,t,ty)) if local else evaluate(c.map)
        take=(cv+.004<cv0) and c.cl!=0
        out[arm]=(c,d,take,cv,w)
    return out,cv0,w0
def predict(job,save=True):
    g,f,j,r,m=job
    (u,e,form,eta,_,Q,t,te,xx),menu,eps=draw(job)
    physics=device(g,f)(j,m)
    def measure(z):return physics(z)[0]
    decisions,trace,W=learn(u,measure(u)+e,form,eta,measure,menu,eps)
    ty=measure(t)@Q+te
    offered,cv0,w0=offer(decisions,W,t,ty)
    # Only now evaluate the committed maps on test inputs. Labels are obtained in score().
    S0=(linear(xx['S'])@decisions['local'][0].a)[:,-1]
    R0=linear(xx['R'])[:,-1]@w0
    trace.update(t=t,ty=ty,cv0=cv0,S0=S0,R0=R0,arms=np.array(REQUIRED))
    recs=[];lr={};cache={}
    for arm,(rule,diag,take,cv,w) in offered.items():
        h=fingerprint(encode(rule.map.record()))
        if h not in cache:cache[h]=np.concatenate((linear(xx['R']),rule.map(xx['R'])),axis=-1)[:,-1]@w
        raw=cache[h];used=raw if take else R0
        src=S0 if arm=='local_rebuild' else rule.predict(xx['S'])[:,-1]
        assert np.isfinite(raw).all() and np.isfinite(src).all()
        assert np.max(abs(rule.map(xx['I'])),initial=0.)<1.e-7
        lr[h]=w.tolist()
        recs.append(dict(S=src,R=used,forced=raw,selected=rule.cl,diagnosis=diag,reuse=int(take),cv=cv,
            rule=rule.name,sha=h,write=int(rule.cl!=0 and arm!='local_rebuild')))
    for k in recs[0]:trace[k]=np.asarray([row[k] for row in recs])
    trace.update(local_weights=encode(lr),local_map=encode(decisions['local_rebuild'][0].map.record()))
    if not save:return trace
    fn=dest(g)/'pred'/name(job)
    with fn.open('xb') as f:np.savez_compressed(f,**trace)
    return fn
def score(job):
    g,f,j,r,m=job;root=dest(g)
    (_,_,_,_,_,Q,_,_,xx),_,_=draw(job)
    sensor=device(g,f)(j,m)
    ys=sensor(xx['S'])[0][:,-1];yr=sensor(xx['R'])[0][:,-1]@Q
    with (root/'raw'/name(job)).open('xb') as fo:np.savez(fo,ys=ys,yr=yr)
    with np.load(root/'pred'/name(job),allow_pickle=False) as a:
        v={key:a[key] for key in ['S0','R0','S','R','forced','selected','reuse','diagnosis','cv','cv0','write','sha','arms','rule','maps','formation','a']}
    def mae(z,ref):return np.abs(z-ref).mean(axis=(-1,-2))
    s0,r0=mae(v['S0'],ys),mae(v['R0'],yr)
    S,R,F=mae(v['S'],ys),mae(v['R'],yr),mae(v['forced'],yr)
    def good(new,base):return base-new>=.02 and new<=.90*base
    maps=json.loads(str(v['maps']));p0=fingerprint(encode(maps['initial_h']))
    rows=[]
    for i,arm in enumerate(v['arms']):
        sel=int(v['selected'][i]);diag=int(v['diagnosis'][i]);reuse=int(v['reuse'][i])
        truth=(0,2,1)[m];rule=str(v['rule'][i])
        joint=good(S[i],s0) and good(R[i],r0)
        rows.append(dict(f=f,j=j,r=r,mode=m,arm=str(arm),R=R[i],forced=F[i],S=S[i],R0=r0,S0=s0,
            reuse=reuse,loop=int(joint),harm=int(R[i]>r0+1e-10),selected=sel,diagnosis=diag,write=int(v['write'][i]),
            truth=truth,rule=rule,sha=str(v['sha'][i]),initial=p0,cv=float(v['cv'][i]),cv0=float(v['cv0']),
            revised=int(rule in ('edit_i','edit_h')),newlaw=int(rule=='edit_h' and str(v['sha'][i])!=p0),
            strict=int(joint and m!=0 and diag==truth==sel and reuse)))
    return rows
def execute(action,g,workers):
    assert g in ('dev','main') and action in ('predict','score','all','audit')
    verify(g);root=dest(g)
    todo=jobs(g);t=time.time()
    if action in ('predict','all'):
        (root/'pred').mkdir(parents=True,exist_ok=False)
        files=[]
        with ProcessPoolExecutor(workers) as ex:
            for fn in ex.map(predict,todo,chunksize=2):
                files.append(fn)
                if len(files)%72==0:print('Committed',len(files),'of',len(todo),round(time.time()-t,1),flush=True)
        verify(g)
        seal(root/'predictions.lock',root,files)
    if action in ('score','all'):
        check(root/'predictions.lock',root)
        (root/'raw').mkdir(exist_ok=False)
        with ProcessPoolExecutor(workers) as ex:
            records=sum((part for part in ex.map(score,todo,chunksize=8)),[])
        with (root/'results.csv').open('x',newline='',encoding='utf8') as h:
            w=csv.DictWriter(h,fieldnames=records[0]);w.writeheader();w.writerows(records)
        subprocess.run([sys.executable,'-B',str(P/'stats30.py'),str(root/'results.csv'),str(root/'stats')],check=True)
    if action in ('all','audit'):
        check(root/'predictions.lock',root)
        subprocess.run([sys.executable,'-B',str(P/'audit30.py'),str(root)],check=True)
        verify(g)
    print('Complete',action,g,round(time.time()-t,1),flush=True)
if __name__=='__main__':execute(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 6)

