"""Out-of-sample goal selection on an explicit rolling-window simulator."""
from runtime import *
from frontier import validate
from integrated import learn
from rotation import worlds as rot
from challenge import worlds as hist
def sig():
    return digest(['frontier_lock.json','control.py','control.md'])
def checked():
    validate();verify('control_lock.json',sig())
def predict(f,A):
    x=np.reshape(A,(-1,8,3))
    p=f(x).reshape(A.shape[:2])
    assert np.isfinite(p).all()
    return p

def deploy(predictor,sensor,init,choices,target):
    # The state is a directly observed displacement plus an eight-command buffer.
    h=init.copy();pos=np.zeros(len(h));track=[];errors=[]
    for t,block in enumerate(choices):
        start=np.broadcast_to(h[:,None,3:,:],(*block.shape[:2],5,3))
        first=np.concatenate([start,block[:,:,0]],axis=2)
        v=predict(predictor,first)
        e=pos[:,None]+v-target[:,None]
        if t+1<len(choices):
            second=np.concatenate([first[:,:,3:,:],block[:,:,1]],axis=2)
            loss=.33*abs(e)+abs(e+predict(predictor,second))
        else:loss=abs(e)
        ix=np.arange(len(h)),loss.argmin(1)
        h=first[ix]
        # Only executed histories reach the environment. No observation updates the forecast.
        pos+=sensor(h)
        track.append(pos.copy())
        errors.append(abs(pos-target))
    final=errors[-1]
    return dict(final=float(final.mean()),within=float(np.mean(final<=1.)),path=float(np.mean(errors)),trajectory=np.column_stack(track).tolist())

def group(g):
    checked()
    G=610+g; rows=[]
    for s,mod,n in [('rotation',rot,3),('history',hist,4)]:
        for j,d in enumerate(mod.make(G)[:n]):
            def sensor(x):
                return rot._signal(G,j,x)[0] if s=='rotation' else hist._response(G,j,x)
            assert np.allclose(sensor(d['x']),d['y'])
            pool,ask,rx,read,seen,done=expose(d,48)
            pred,state=learn(pool,ask,rx,read,True)
            assert seen==state['ids'] and done
            rng=np.random.default_rng([75612,G,j,n])
            h=rng.uniform(-1,1,(8,8,3))
            choices=rng.uniform(-1,1,(6,8,16,2,3,3))
            target=np.tile([-6.,6.],4)
            cache={}
            for k in ('full','v9','grow','gp','gp_raw','simulator'):
                f=pred[k] if k!='simulator' else sensor
                if id(f) not in cache:cache[id(f)]=deploy(f,sensor,h,choices,target)
                rows.append(dict(group=g,suite=s,law=d['name'],arm=k,**cache[id(f)]))
    return rows
def summarize():
    checked()
    data=[r for g in range(16) for r in json.loads((P/'private'/f'control_{g}.json').read_text())]
    B=boot(16,61395);res=[];C=[]
    for name in ('all',*dict.fromkeys(r['law'] for r in data)):
        R=[r for r in data if name=='all' or r['law']==name]
        stats={}
        for arm in dict.fromkeys(r['arm'] for r in R):
            S=[r for r in R if r['arm']==arm]
            assert [r['group'] for r in S]==list(np.repeat(np.arange(16),7 if name=='all' else 1))
            for col in ['final','within','path']:
                v=np.asarray([r[col] for r in S]).reshape(16,-1).mean(1)
                if col=='final':stats[arm]=v
                m,l,h=ci(B,v)
                res.append(dict(law=name,arm=arm,n=len(S),metric=col,mean=m,lo=l,hi=h))
        for ref in ('v9','grow','gp','gp_raw','simulator'):
            cap=3 if name=='all' and ref in ('v9','grow','gp') else 1
            m,l,h=ci(B,stats['full']-stats[ref],cap)
            C.append(dict(law=name,ref=ref,correction=cap,delta=m,low=l,high=h))
            if name=='all':print(ref,m,l,h)
    dump('control.csv',res);dump('control_pairs.csv',C)
if __name__=='__main__':
    if sys.argv[1]=='lock':freeze('control_lock.json',sig())
    elif sys.argv[1]=='run':
        jobs=[g for g in range(16) if not (P/'private'/f'control_{g}.json').exists()]
        t=time.time()
        with ProcessPoolExecutor(5) as ex:
            for g,rows in zip(jobs,ex.map(group,jobs)):
                write(P/'private'/f'control_{g}.json',rows)
                print(g,round(time.time()-t,1),flush=True)
        summarize()
    else:summarize()
