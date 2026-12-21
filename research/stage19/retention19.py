"""Exploratory rolling comparison after the main results were unsealed.

Keep at most five evicted predictors for exact recovery on pilot one.
No extra source can enter a revision, action committee or part swap.
Both arms run forward from empty memory, with the opposite return device,
fresh acquisition noise and fresh action pools. The device families are old.
"""
from score19 import *


def visit(agent,cache,measure,seed):
    # Only the first common pilot is fetched up front. The wrapper reuses it
    # when falling through to the original experiment without charging twice.
    r=measure(None)
    u=PILOTS[:1].copy()
    y=measure(u[0])[None]
    if (cache and precheck(agent.rows,u,y)!='match' and
            precheck(cache,u,y)=='match'):
        case=Case(r,u,y)
        choices=[case.single(b)[0] for b in cache]
        w=select(choices)
        assert w.action=='keep' and w.cost<0
        agent.clock+=1
        return w,1,True
    requests=[]
    def wrapped(x):
        i=len(requests)
        requests.append(i)
        if not i:
            assert x is None
            return r.copy()
        if i==1:
            np.testing.assert_array_equal(x,u[0])
            return y[0].copy()
        return measure(x)
    before={b['id']:b for b in agent.rows}
    case,w,*_=experiment(agent,wrapped,seed)
    assert len(requests)==case.n+1
    if cache is not None:
        for i in sorted(set(before)-{b['id'] for b in agent.rows}):
            b=before[i]
            cache.append(dict(id=i,model=b['model'],u=b['u'][:1],y=b['y'][:1]))
            if len(cache)>5:
                cache.pop(0)
    return w,case.n,False


def run_arm(seq,c,g,enabled):
    agent=Agent()
    cache=[] if enabled else None
    rows=[]
    for k,(_,dev) in enumerate(seq):
        seed=[*seeds(c,g,k),1907114]
        meter=Meter(dev,seed)
        w,n,saved=visit(agent,cache,meter,opaque(seed))
        assert meter.used==4+8*n
        assert agent.clock==k+1 and len(agent.rows)<=5 and len(cache or [])<=5
        if cache:
            assert not {r['id'] for r in cache}.intersection(r['id'] for r in agent.rows)
        state=encode(agent.record())
        extra=encode(cache) if cache else ''
        rows.append((w,n,saved,len(state),len(extra)))
        agent=Agent.restore(state)
        if extra:cache=json.loads(extra)
    return rows


def paired(sid):
    c,g=sid[0],int(sid[1])
    seq=stream(c,g)
    # Counterbalance A/B while keeping the original visit order.
    expected=1-g%2
    seq=[(role,seq[expected][1] if role=='return' else f) for role,f in seq]
    arms={a:run_arm(seq,c,g,a=='extra') for a in ('base','extra')}
    rows=[]
    diverged=False
    for k,(role,dev) in enumerate(seq):
        if not diverged and not arms['extra'][k][2]:
            assert info(arms['base'][k][0])==info(arms['extra'][k][0])
            assert arms['base'][k][1]==arms['extra'][k][1]
        diverged|=arms['extra'][k][2]
        r=dict(stream=sid,visit=k,role=role,expected=expected if role=='return' else -1)
        for a,records in arms.items():
            w,n,hit,main,extra=records[k]
            returned=w.action=='keep' and n==1
            restored=(role=='return' and returned and w.src==(expected,) and
                      w.m.key()==records[expected][0].m.key())
            r.update({a+'_n':n,a+'_bytes':main+extra,a+'_archive_bytes':extra,
                      a+'_from_archive':int(hit),a+'_action':w.action,a+'_key':w.m.key(),
                      a+'_first_source':w.src[0] if returned else -1,
                      a+'_restored':int(restored),a+'_false':int(returned and not restored)})
        for h in (8,32):
            t=np.random.default_rng([*seeds(c,g,k),1907115,h]).uniform(-1,1,(1024,h,2))
            truth=dev(t)
            for a,records in arms.items():
                r[a+str(h)]=deviation(records[k][0].m.rollout(t)[:,-1],truth)
        rows.append(r)
    return rows


if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows=[r for block in pool.map(paired,[c+str(i) for c in 'abcd' for i in range(8)])
              for r in block]
    assert len(rows)==352
    for a in ('base','extra'):
        for role in ('return','all'):
            t=[r for r in rows if role=='all' or r['role']==role]
            print(a,role,{k:sum(r[a+'_'+k] for r in t)
                  for k in ('n','restored','false','from_archive')},
                  'mean bytes',mean(r[a+'_bytes'] for r in t),
                  '8/32 MAE',[mean(r[a+h] for r in t) for h in ('8','32')])
    p=P/'results'/'retention.csv'
    if p.exists():
        saved=read(p)
        assert len(saved)==len(rows)
        for u,v in zip(saved,rows):
            assert u.keys()==v.keys()
            for key,item in u.items():
                if str(v[key])!=item:
                    assert abs(float(v[key])-float(item))<1e-9
        print('PASS online retention comparison')
    else:
        write(p,rows)
