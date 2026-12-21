"""Two additional tests on disjoint paid samples. No dependence on the primary outcomes."""
from run import *
from itertools import combinations
POL=['active','random','cover']
OUT=P/'results'/'followup'
def seal():
    assert sha(P/'FOLLOWUP.md')=='cee89baa46f3e0ca13d3e945a8e743bad7a108bcda60d5fc443e39982d662f93'
    lock('study')
    return key([sha(P/'FOLLOWUP.md'),sha(P/'followup.py'),lock('study')])
def enrolled(c,g,s,fc,fd):
    _,u,a=paid(fc,c,g,s,1)
    rng=np.random.default_rng([230202,ord(c),g,s])
    b=measure(fd,u)+rng.normal(0,.06,a.shape)
    tests={'replay':u,'shift':.85*u+.15*rng.uniform(-1,1,u.shape)}
    d=((a-b)**2).sum((1,2))
    pairs=dict(active=np.argsort(-d,kind='stable')[:2].tolist(),random=[0,1],
        cover=list(max(combinations(range(12),2),key=lambda p:np.sum((u[p[0]]-u[p[1]])**2))))
    result={}
    for testname,x in tests.items():
        for true,f in enumerate([fc,fd]):
            eps=rng.normal(0,.06,(2,8,5))
            for method,p in pairs.items():
                z=measure(f,x[p])+eps
                diff=np.sum((a[p]-z)**2)-np.sum((b[p]-z)**2)
                result[testname+'_'+method+str(true)]=dict(ids=p,diff=float(diff))
    return result
def probe(a,b,u,y,seed):
    pool=generate_pool([230104,*seed])
    ids,ca,cb=witness(a,b,pool,u)
    x=a.rollout(pool.reshape(-1,8,2)).reshape(64,2,8,5)
    v=b.rollout(pool.reshape(-1,8,2)).reshape(64,2,8,5)
    dis=.58*np.mean(abs(x-v),(1,2,3))+.42*np.mean(abs(x[:,:,7]-v[:,:,7]),(1,2))
    norm=.2+.5*np.mean(abs(x)+abs(v),(1,2,3))
    choices={**ids,'contrast':ids['active'],'active':int(np.argmax(dis/norm))}
    eps=np.random.default_rng([230105,*seed]).normal(0,.06,(2,8,5))
    rec={}
    for mode,i in choices.items():
        obs=measure(y,pool[i])+eps
        gain=risk(x[i],obs)-risk(v[i],obs)
        z=decision(ca[i],cb[i],obs)
        sw=int(z>1.645 if mode=='contrast' else gain>=.02)
        rec[mode]=dict(i=i,z=float(z),adv=float(gain),switch=sw)
    return rec
def runone(job):
    path,c,g,s=job
    seq=sequence(c,g)
    info0=dict(stream=c+str(g),rep=s)
    info0['enroll']=enrolled(c,g,s,seq[1][1],seq[2][1])
    log=[];pred={}
    agent=Agent()
    for k,(role,f) in enumerate(seq):
        r,u,y=paid(f,c,g,s,k)
        z,m,arms,_,_=agent.train(r,u,y)
        out=dict(k=k,paid=z['paid'],winner=z['winner'])
        if k>=3:
            indep=np.random.default_rng([230106,ord(c),g,s,k]).uniform(-1,1,(64,8,2))
            name=rival(m,z,indep)
            out.update(challenger=name,probes=probe(arms['main'],m[name],u,f,[ord(c),g,s,k]))
            for key0,model in [('main',arms['main']),('alt',m[name])]:
                pred[str(k)+key0]=model.rollout(test(c,g,s,k,8))[:,-1]
        log.append(out)
    info0['log']=log
    p=path/(c+str(g)+'_'+str(s)+'.npz')
    np.savez(p,**pred)
    info0['forecasts']=sha(p)
    return info0
def gradeone(path,record):
    sid=record['stream'];s=record['rep'];c=sid[0];g=int(sid[1])
    e=record['enroll']
    ident=dict(stream=sid,rep=s)
    for mode in ['replay','shift']:
        for pol in POL:
            k=mode+'_'+pol
            err=lambda d:int(d>0)+.5*int(d==0)
            ident[k]=.5*(err(e[k+'0']['diff'])+err(-e[k+'1']['diff']))
    rows=[]
    p=path/(sid+'_'+str(s)+'.npz')
    assert sha(p)==record['forecasts']
    with np.load(p) as preds:
        for k,(role,f) in enumerate(sequence(c,g)):
            if k<3:continue
            q=record['log'][k];assert k==q['k']
            truth=f(test(c,g,s,k,8))
            a,b=[mae(preds[str(k)+nm],truth) for nm in ['main','alt']]
            row=dict(stream=sid,rep=s,role=role,main=a,alt=b,can_correct=win(b,a),can_harm=win(a,b))
            for name,v in q['probes'].items():
                sw=v['switch']
                row.update({name:b if sw else a,name+'_switch':sw,name+'_correct':sw*win(b,a),name+'_wrong':sw*win(a,b)})
            rows.append(row)
    return ident,rows
def summarize(a,b):
    names=[c+str(i) for c in CODES for i in range(8)]
    rng=np.random.default_rng(230201)
    draw=rng.integers(0,8,(30000,4,8))+np.arange(4)[None,:,None]*8
    summary=[]
    for task in ['replay','shift','open']:
        tab=b if task=='open' else a
        prefix='' if tab is b else task+'_'
        vec=lambda k:np.array([mean(q[prefix+k] for q in tab if q['stream']==nm) for nm in names])
        for ctrl in (['random','cover','main'] if tab is b else ['random','cover']):
            x,y=vec('active'),vec(ctrl);d=x-y
            lo,hi=np.quantile(d[draw].mean((1,2)),[.025/7,1-.025/7])
            summary.append(dict(task=task,control=ctrl,active=x.mean(),ref=y.mean(),delta=d.mean(),lo=lo,hi=hi,passed=int(hi<0)))
    return summary
def main(path,n):
    stamp=seal();path.mkdir(exist_ok=False,parents=True)
    jobs0=[(path,c,g,s) for c in CODES for g in range(8) for s in range(3,6)]
    with ProcessPoolExecutor(n) as pool:records=list(pool.map(runone,jobs0))
    assert seal()==stamp
    OUT.mkdir(exist_ok=False)
    log=OUT/'decisions.jsonl'
    log.write_text(''.join(dump(r)+'\n' for r in records),encoding='utf8',newline='\n')
    (OUT/'sealed.json').write_text(dump(dict(study=stamp,decisions=sha(log))),encoding='utf8')
    aa=[];bb=[]
    for line0 in log.read_text('utf8').splitlines():
        i,rows=gradeone(path,json.loads(line0));aa.append(i);bb.extend(rows)
    assert len(aa)==96 and len(bb)==192
    save(OUT/'identity.csv',aa);save(OUT/'open.csv',bb);save(OUT/'tests.csv',summarize(aa,bb))
    print('Sealed',sha(log))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
