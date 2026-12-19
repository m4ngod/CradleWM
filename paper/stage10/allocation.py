from runtime import *
from query import Design,Curve,trace,Proposal
import rival
from study import check
def sig():return digest(['locked.json','allocation.py','query.py','allocation.md'])
def locked():
    check();verify('allocation_lock.json',sig())
def cases(g):
    from bridge import worlds as b
    # Original source records only. Every placement differs from the original.
    D=json.loads((P/'private'/f'base_{g}.json').read_text())
    bank=[Curve(**d['curve']) for d in D if 'curve' in d]
    np.random.default_rng([952719,g]).shuffle(bank)
    for phase in range(3):
        X=np.random.default_rng([26834,g,phase]).uniform(-1,1,(512,8,3))
        X[464:]=np.sign(X[464:])*abs(X[464:])**.55
        tasks=[]
        for j in range(4):
            outer=(j+1+phase)%4
            rng=np.random.default_rng([239802,g,phase,j])
            a,bx,_=rng.permutation(3)
            gain=rng.choice([-1,1])*rng.uniform(4.,4.9)
            Y=gain*b._outer(X[:,:,a],X[:,:,bx],outer,lambda u:b._curve(g,j,u))
            tasks.append(dict(x=X,y=Y,noise=rng.normal(0,SD,len(X)),j=j,outer=outer))
        yield bank,tasks

def run(g):
    locked()
    result=[]
    for phase,(bank,tasks) in enumerate(cases(g)):
        X=tasks[0]['x']; plan=Design(X[:192],bank)
        idx=[];sc=trace(X[208:])
        for task in tasks:
            pool,read,rx,review,seen,done=expose(task,24)
            ids,y=plan.choose(read,24,True);assert ids==seen
            idx.append(ids)
        static,_=plan.choose(lambda i:0.,48,False)
        def track(d,name,f,used=False):
            p=f.call(sc) if isinstance(f,Proposal) else f(X[208:])
            target=d['y'][208:];e=p-target
            result.append(dict(g=g,phase=phase,j=d['j'],outer=d['outer'],arm=name,
                mae=float(abs(e[:256]).mean()),shift=float(abs(e[256:]).mean()),transfer=int(used),
                recovery=int(np.linalg.norm(e[:256])<=.20*np.linalg.norm(target[:256]))))
        permutation=np.random.default_rng([301665,g,phase]).permutation(4)
        perm=dict(zip(permutation,np.roll(permutation,1)))
        for j,task in enumerate(tasks):
            for arm,ix in [('active',idx[j]),('static',static),('swapped',idx[perm[j]])]:
                for n in (16,24):
                    pool,read,rx,review,seen,done=expose(task,n)
                    y=np.array([read(i) for i in ix[:n]])
                    assert len(set(seen))==n and seen[:8]==list(range(8))
                    gp=rival.fit(pool[ix[:n]],y) if arm=='active' and n==16 else None
                    cold,p,used=plan.learn(ix[:n],y,rx,review)
                    assert done
                    tag=arm+str(n+16)
                    track(task,tag,p,used)
                    if arm=='active':track(task,'cold'+str(n+16),cold)
                    if gp is not None:track(task,'gp32',gp)
            pool,read,rx,review,seen,done=expose(task,48)
            y=np.array([read(i) for i in static])
            gp=rival.fit(pool[static],y)
            base,_,_=plan.learn(static,y,rx,review)
            track(task,'gp64',gp);track(task,'cold64',base)
    return result
def report():
    locked()
    data=[r for i in range(32) for r in json.loads((P/'private'/f'allocation_{i}.json').read_text())]
    B=boot(32,593476)
    means=[];pairs=[]
    for loc in [-1,0,1,2,3]:
        R=[r for r in data if loc==-1 or loc==r['outer']]
        stats={}
        for arm in dict.fromkeys(r['arm'] for r in R):
            a=[r for r in R if r['arm']==arm]
            assert [r['g'] for r in a]==list(np.repeat(np.arange(32),12 if loc==-1 else 3))
            for k in ('mae','shift','recovery','transfer'):
                v=np.asarray([r[k] for r in a]).reshape(32,-1).mean(1)
                m,l,h=ci(B,v)
                means.append(dict(placement=loc,arm=arm,n=len(a),metric=k,mean=m,low=l,high=h))
                if k=='mae':stats[arm]=v
        for n in (32,40):
            arm='active'+str(n)
            refs=[s+str(n) for s in ('static','swapped','cold')]+['cold64','gp64','gp32']
            for ref in refs:
                count=5 if loc==-1 and n==32 and ref!='gp32' else 1
                v,l,h=ci(B,stats[arm]-stats[ref],count)
                pairs.append(dict(placement=loc,arm=arm,ref=ref,correction=count,delta=v,low=l,high=h))
                if count==5:print(arm,ref,v,l,h)
    dump('allocation.csv',means);dump('allocation_pairs.csv',pairs)
if __name__=='__main__':
    if sys.argv[1]=='lock':freeze('allocation_lock.json',sig())
    elif sys.argv[1]=='run':
        locked();jobs=[g for g in range(32) if not (P/'private'/f'allocation_{g}.json').exists()]
        t=time.time()
        with ProcessPoolExecutor(8) as ex:
            for g,rows in zip(jobs,ex.map(run,jobs)):
                write(P/'private'/f'allocation_{g}.json',rows)
                if (g+1)%4==0:print(g+1,round(time.time()-t,2),flush=True)
        report()
    else:report()
