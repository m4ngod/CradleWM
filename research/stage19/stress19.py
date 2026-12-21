"""Exploratory repeat checks selected after the main scores.
No labels or test samples enter any decision. No main table is changed.
"""
from score19 import *
targets=[('a0',9),('a5',6),('c1',5)]
def fit(job):
    sid,k,rep=job
    c,g=sid[0],int(sid[1])
    seq=stream(c,g)
    a=Agent()
    seen=set()
    for j,(_,dev) in enumerate(seq[:k+1]):
        seed=seeds(c,g,j) if rep==0 else [*seeds(c,g,j),39571,rep]
        before=encode(a.record())
        case,w,opts,added,events,reason=experiment(a,Meter(dev,seed),opaque(seed))
        a=Agent.restore(encode(a.record()))
        if j<k:seen.update(digest(signature(q)) for q in opts if signature(q))
    if rep==0:
        assert digest(a.record())==lines(P/'evidence'/'new'/'active'/sid/'log.jsonl')[k]['after']
    novel=bool(w.action in NEW and signature(w) and digest(signature(w)) not in seen)
    matched=replay_random(Agent.restore(before),case,dev,seed,events)
    cover=replay_random(Agent.restore(before),case,dev,seed,events,True)
    ctrl=controls(opts,w)
    flag=case.n<12 and w.action in NEW+EDITS+COMPOSE+('reuse',) and any(
        e['changed'] and any(i['index']!=i['coverage_choice'] for i in e['gain']['steps']) for e in events)
    tag=dict(stream=sid,visit=k,role=seq[k][0],rep=rep,n=case.n,action=w.action,novel=int(novel),chain=int(flag))
    test_u=np.random.default_rng([*seed,659002]).uniform(-1,1,(4096 if rep==0 else 1024,8,2))
    truth=dev(test_u)
    errors={name:deviation(model.rollout(test_u)[:,-1],truth) for name,model in
             dict(cwm=w.m,matched=matched.m,coverage=cover.m,minus=ctrl['minus'].m,cold=ctrl['cold'].m,no_new=ctrl['no_new'].m).items()}
    errors['forget']=deviation(w.m.rollout(test_u,True)[:,-1],truth)
    errors['cut']=deviation(w.m.rollout(test_u,cut=True)[:,-1],truth)
    x=errors['cwm']
    edges=sum(node['parent']>=0 for node in (w.m.op or {}).get('nodes',[]))
    return dict(**tag,**errors,edges=edges,chain_win=int(flag)*win(x,errors['matched'],errors['coverage'],errors['minus']),
                memory=int(novel and w.m.op and stateful(w.m.op) or False)*win(x,errors['forget'],errors['no_new']),
                dependency=int(edges>0)*win(x,errors['cut']))
if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(max_workers=12) as pool:
        results=list(pool.map(fit,[(sid,k,r) for r in range(13) for sid,k in targets]))
    write(P/'results'/'repeat.csv',results)
    print('PASS',len(results))

