"""Exploratory second test set for ALL active visits. Same training data.
Reconstruct decisions and controls before evaluating 4096 independent probes.
"""
from score19 import *
def evaluate_again(work):
    sid,primary=work
    c,g=sid[0],int(sid[1]);seq=stream(c,g)
    f=P/'evidence'/'new'/'active'/sid
    logs=lines(f/'log.jsonl')
    states=lines(f/'memory.jsonl')
    rows=[]
    no_language=Agent('static')
    with np.load(f/'obs.npz') as z:
        for k,(_,dev) in enumerate(seq):
            seed=seeds(c,g,k)
            before=Agent.restore(encode(states[k-1])) if k else Agent()
            r,u,y=[z[str(k)+j] for j in 'ruy']
            meter=Meter(dev,seed)
            np.testing.assert_allclose(meter(None),r,atol=1e-12)
            for a,b in zip(u,y):np.testing.assert_allclose(meter(a),b,atol=1e-12)
            case=Case(r,u,y)
            menu=case.menu(before.rows,before.lex,True)
            w=select(menu)
            log=logs[k]
            ctrl=controls(menu,w)
            ctrl['matched']=replay_random(before,case,dev,seed,log['checks'])
            ctrl['coverage']=replay_random(before,case,dev,seed,log['checks'],True)
            ctrl['static']=no_language.update(Case(r,u,y,False))[0]
            for label in ['matched','coverage','static']:assert info(ctrl[label])==log[label]
            assert info(w)==log['decision']
            assert primary[k]['key']==w.m.key()
            models={a:ctrl[a].m for a in ('matched','coverage','static','no_new','minus','no_reuse','either','cold')}
            models['cwm']=w.m
            # No fitting from here to the end of this visit.
            test_u=np.random.default_rng([*seed,659002]).uniform(-1,1,(4096,8,2))
            truth=dev(test_u)
            cache={};errors={}
            for a,m in models.items():
                key=m.key()
                if key not in cache:cache[key]=deviation(m.rollout(test_u)[:,-1],truth)
                errors[a]=cache[key]
            errors['forget']=deviation(w.m.rollout(test_u,True)[:,-1],truth) if w.m.op else errors['cwm']
            errors['cut']=deviation(w.m.rollout(test_u,cut=True)[:,-1],truth) if w.m.op else errors['cwm']
            v=errors['cwm'];s=primary[k]
            useful=int(s['novel'])*win(v,errors['static'],errors['no_new'])
            targeted=win(v,errors['matched'],errors['coverage'])
            item=dict(stream=sid,visit=k,role=s['role'],action=w.action,**errors,
                  targeted=targeted,chain=int(s['chain']),chain_both=int(s['chain'])*targeted*win(v,errors['minus']),
                  useful=useful,confirmed=useful*int(s['stateful'])*win(v,errors['forget']),
                  reuse_win=int(s['reuse'])*win(v,errors['no_reuse'],errors['cold']),
                  local_win=int(s['located'])*win(v,errors['cold'],deviation(
                       Box.load(logs[0]['model']).rollout(test_u)[:,-1],truth)))
            rows.append(item)
    return rows
if __name__=='__main__':
    verify()
    primary=read(P/'results/new/scores.csv')
    by_stream=collections.defaultdict(list)
    for a in primary:
        if a['policy']=='active':by_stream[a['stream']].append(a)
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows=[r for block in pool.map(evaluate_again,sorted(by_stream.items())) for r in block]
    assert len(rows)==352
    write(P/'results'/'holdout.csv',rows)
    print('PASS',len(rows),4096)

