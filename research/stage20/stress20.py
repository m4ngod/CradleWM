"""Post hoc stability check: eight new curricula for each of the same 32 worlds.
No primary seed, probe sequence, model parameter or baseline is selected by result.
"""
from probe20 import *
from check20 import compare

def attempt(args):
    rep,c,g=args
    rng=sd([207520,rep,ord(c),g])
    devices=importlib.import_module('worlds.fresh_'+c).make(g)
    ix=[*rng.permutation(4),*rng.permutation(5)+4]
    stream=[(NAMES[j],devices[j]) for j in ix]
    agent=CradleWM()
    acquired=[]
    for k,(_,f) in enumerate(stream):
        r,u,y=measure(f,[207521,rep,ord(c),g,k],12 if k<4 else 3)
        w=agent.learn(r,u,y)
        if k<4:continue
        arms=detailed(agent)
        arms['sysid']=Choice('sysid',(),independent(u,y,r),0.)
        acquired.append((k,w,arms))
    rows=[]
    for k,w,arms in acquired:
        name,dev=stream[k]
        test=sd([207522,rep,ord(c),g,k]).uniform(-1,1,(512,8,2))
        gold=dev(test)
        pair=w.name in PAIR
        mix=name in ('ab','cd')
        rec=[stream[j][0] for j in w.src]
        rr=int(mix and pair and identity(rec[0],g)[0]==name[0])
        dd=int(mix and pair and identity(rec[1],g)[1]==name[1])
        item=dict(repeat=rep,stream=c+str(g),visit=k,schedule=','.join(v for v,f in stream),
                 role=name,mix=int(mix),method=w.name,origins=','.join(rec),
                 used=int(pair),receiver=rr,driver=dd,correct=rr*dd)
        cache={}
        for label,v in arms.items():
            if id(v.model) not in cache:
                cache[id(v.model)]=mae(v.rollout(test)[:,-1],gold)
            item[label]=cache[id(v.model)]
        item['strict']=item['correct']*strict(item['cwm'],*[item[a] for a in
                   ('single','stage19','cold','either','sysid','direct','drop_r','drop_d')])
        rows.append(item)
    return rows

def aggregates(rows):
    final=[]
    for rep in range(8):
        mixed=[r for r in rows if r['repeat']==rep and r['mix']]
        other=[r for r in rows if r['repeat']==rep and not r['mix']]
        assert len(mixed)==64 and len(other)==96
        data=dict(repeat=rep)
        for key in ('used','receiver','driver','correct','strict'):
            data[key]=sum(r[key] for r in mixed)
        data['offtarget']=sum(r['used'] for r in other)
        for key in ('cwm','single','stage19','sysid','direct','rewire'):
            data[key]=mean(r[key] for r in mixed)
        data['relative']=1-data['cwm']/data['single']
        final.append(data)
    return final
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows=[]
        for block in pool.map(attempt,[(rep,c,g) for rep in range(8) for c in 'efgh' for g in range(8)]):
            rows.extend(block)
            if len(rows)%160==0:print('tests complete',len(rows),flush=True)
    summary=aggregates(rows)
    for f,data in [('stress.csv',rows),('orders.csv',summary)]:
        target=P/'results'/f
        if target.exists():compare(read(target),data)
        else:write(target,data)
    print('PASS',len(rows),'order stress visits')

