"""Exploratory diagnostics, separated from the sealed primary comparisons."""
from score18 import *
def inspect_stream(args):
    root,c,g=args
    name=c+str(g)
    auto=root/'auto'/name;full=root/'full'/name
    logs=jlines(auto/'log.jsonl')
    states=jlines(auto/'memory.jsonl')
    # Counterfactual budget: only the achieved total per stream is shared.
    # Distribute as evenly as possible, not using roles or losses.
    total=sum(d['n'] for d in logs[2:])
    fixed=np.full(9,total//9)
    fixed[np.random.default_rng([181823,ord(c),g]).permutation(9)[:total%9]]+=1
    assert sum(fixed)==total
    agent=Agent()
    records=[]
    with np.load(full/'obs.npz') as full_obs,np.load(auto/'obs.npz') as paid:
        for k,n in enumerate([12,12,*fixed.tolist()]):
            d=logs[k]
            prior=Agent.restore(encode(states[k-1])) if k else Agent()
            r,u,y=[paid[str(k)+t] for t in 'ruy']
            # Verify acquired arrays are the corresponding full-data prefix.
            for t,z in zip('ruy',(r,u,y)):np.testing.assert_array_equal(z,full_obs[str(k)+t][:len(z)])
            # Rerun every intermediate decision without access to future measurements.
            def measured(key):
                if key is None:return r
                j=measured.used;measured.used+=1
                assert j<len(y)
                np.testing.assert_array_equal(key,u[j])
                return y[j]
            measured.used=0
            # Only unqueried ACTIONS are accessible to the controller.
            actions,_,cap,adaptive=schedule(c,g,k,'auto')
            case,why,events=acquire(prior,measured,actions,cap,adaptive)
            assert measured.used==d['n'] and why==d['why'] and events==d['checks']
            q,_,_=prior.update(case)
            assert q.m.key()==d['proposal']['key'] and digest(prior.record())==d['after']
            eq=Case(r,full_obs[str(k)+'u'][:n],full_obs[str(k)+'y'][:n])
            p,_,_=agent.update(eq)
            agent=Agent.restore(encode(agent.record()))
            records.append((p.m,q.m))
    # Forecasting and scoring only after all matched decisions in this stream.
    canonical=sequence(c,g);out=[]
    for k,(p,q) in enumerate(records):
        idx=order(c,g)[k]
        row=dict(stream=name,visit=k,role=ROLES[idx],auto=logs[k]['n'],even=12 if k<2 else int(fixed[k-2]))
        for h in (8,32):
            t=tests(c,g,k,h);truth=canonical[idx](t)
            for label,m in [('auto',q),('even',p)]:row[label+str(h)]=deviation(m.rollout(t)[:,-1],truth)
        out.append(row)
    return out

def diagnostics(base,out):
    assert seal(base)==json.loads((out/'inputs.json').read_text())['predictions']
    jobs0=[(base,c,g) for c in 'abcd' for g in range(8)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        match=list(chain.from_iterable(pool.map(inspect_stream,jobs0)))
    scores=read(out/'scores.csv')
    for z,t in zip(match,[r for r in scores if r['policy']=='auto']):
        assert z['stream']==t['stream'] and z['role']==t['role']
        for h in ('8','32'):assert abs(z['auto'+h]-float(t['cwm'+h]))<1e-8
    write(out/'matched_cost.csv',match)
    # All following oracle diagnostics operate only on saved predictions.
    details=[]
    for s in scores:
        k=int(s['visit'])
        if k<2:continue
        scope=s['policy'];sid=s['stream']
        root=base/scope/sid
        d=jlines(root/'log.jsonl')[k]
        idx=ROLES.index(s['role'])
        t=tests(sid[0],int(sid[1]),k,8)
        truth=sequence(sid[0],int(sid[1]))[idx](t)
        with np.load(root/'pred.npz') as f:
            errs=abs(f[str(k)+'_menu']-truth).mean((1,2))
        props=d['proposals']
        def check(actions):
            ids=[i for i,p in enumerate(props) if p['action'] in actions]
            if not ids:return ''
            return float(min(errs[i] for i in ids))
        both=min(float(s['either8']),float(s['cold8']),float(s['no_cross8']))
        row=dict(policy=scope,stream=sid,role=s['role'],action=s['action'],
                reverse=int(s['role']=='cross' and s['action']=='swap' and s['source']=='1,0'),
                oracle_correct=int(s['on_target']!='' and win(float(s['on_target']),both)),
                beats_reverse=int(s['on_target']!='' and float(s['on_target'])<float(s['reverse'])),
                best_swap=check(('swap',)),best_join=check(('join',)),best_import=check(('reuse',)),
                reuse_opportunity=int(any(z['action']=='reuse' and z['src']==[6] for z in props) and idx==10),
                reset_difference=float(s['no_register8'])-float(s['cwm8']),
                erase_difference=float(s['erase8'])-float(s['cwm8']),
                op_key=digest(d['model']['op']) if d['model']['op'] else '',
                op_shape=encode(shape(d['model']['op'])) if d['model']['op'] else '')
        details.append(row)
    write(out/'additional.csv',details)
    print('PASS 352 stopping paths and equal-total allocation')
if __name__=='__main__':
    diagnostics(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

