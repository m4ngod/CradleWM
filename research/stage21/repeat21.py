"""Conditional selection robustness only. Same 3 training trajectories, same 512 test paths.
32 independent held-out validation batches per visit. No feedback to the stream."""
from validation21 import *
from stress21 import Simple
def assess(job):
    root,c,g,rep=job
    sid=c+str(g)
    path=root/(sid+'_'+str(rep))
    records=[json.loads(s) for s in (path/'log.jsonl').read_text('utf8').splitlines()]
    oldagent=old.Agent()
    out=[]
    with np.load(path/'obs.npz') as z:
        for k,(role,device) in enumerate(curriculum(c,g)):
            r,u,y=[z[str(k)+a] for a in 'ruy']
            log=records[k]
            assert key([r,u,y])==log['obs'] and key(oldagent.record())==log['before']
            previous,menu,_=oldagent.update(old.Case(r,u,y))
            assert key(oldagent.record())==log['after']
            oldagent=old.Agent.restore(old.encode(oldagent.record()))
            if k<3:continue
            models0=models(r,u,y,log['candidates'])
            models0[previous.action]=previous.m
            scores=log['scores']
            assert list(sorted(models0))==sorted(v['name'] for v in scores)
            local=old.select([q for q in menu if q.action in old.LOCAL]).m
            rng=np.random.default_rng([219107,ord(c),g,rep,k])
            x=rng.uniform(-1,1,(384,8,2))
            target=np.stack([device(x[:,:step]) for step in range(1,9)],axis=1)+rng.normal(0,.06,(384,8,5))
            def risk_batch(model):
                d=np.abs(model.rollout(x)-target)
                return (.58*d.mean((1,2))+.42*d[:,-1].mean(1)).reshape(32,12)
            loss={name:risk_batch(m) for name,m in models0.items()};fromzero=risk_batch(local)
            test=probes(c,g,rep,k,8)
            outcome=device(test)
            score=lambda m:mae(m.rollout(test)[:,-1],outcome)
            errors={name:score(m) for name,m in models0.items()};cold_err=score(local)
            erased={}
            for v in scores:
                if v['src']==1:
                    model=deepcopy(models0[v['name']])
                    assert key(model.nodes)==records[1]['op_hash']
                    model.nodes=reset_nodes(model.nodes);model.instant=True
                    erased[v['name']]=score(model)
            # Same fixed basis as the supplemental C control, with short-visit ridge penalty.
            nodes=[unpack(np.array([a,.72,0,1.,0.,-1,0.,0.])) for a in np.pi*np.array([0,.5,.25])]
            m=Simple(r,u,y,nodes);v=y-m.offset
            xx=np.concatenate([last(v),m.features(u)],-1).reshape(24,-1)
            ridge=np.full(xx.shape[1],.26);ridge[:5]*=1.6
            m.w=reg(xx,v.reshape(-1,5),ridge)
            fixed=score(m)
            for extra in [3,12]:
                for j in range(32):
                    values={name:a[j,:extra].mean() for name,a in loss.items()}
                    sel=pick(scores,values)
                    no=pick([q for q in scores if q['action']!='reuse'],values)
                    fresh=pick([q for q in scores if q['action']=='create'],values)
                    cold=cold_err if fromzero[j,:extra].mean()<=values[fresh['name']] else errors[fresh['name']]
                    name=sel['name'];e=errors[name];b=errors[no['name']]
                    same=int(sel['action']=='reuse' and sel['src']==1)
                    clear=erased.get(name,e)
                    out.append(dict(stream=sid,role=role,repeat=rep,extra=extra,batch=j,
                        chosen_name=name,chosen=e,noreuse=b,cold=cold,cleared=clear,fixed=fixed,
                        reuse=int(sel['action']=='reuse'),from_c=same,strict=int(role=='R' and same and win(e,b,cold,clear))))
    return out

if __name__=='__main__':
    verify()
    root=P/'runs'
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root)
    with ProcessPoolExecutor(8) as pool:out=[r for a in pool.map(assess,jobs(root)) for r in a]
    assert len(out)==8192
    confirmed={(r['stream'],int(r['repeat'])) for r in read(P/'results/main/scores.csv') if r['role']=='C' and int(r['confirmed'])}
    for r in out:r['joint']=int(r['strict'] and (r['stream'],r['repeat']) in confirmed)
    save(P/'results/repeat.csv',out)
    for n in [3,12]:
        for role in 'RN':
            a=[r for r in out if r['extra']==n and r['role']==role]
            print(n,role,'selected no-use fixed',*[round(mean(r[k] for r in a),6) for k in ('chosen','noreuse','fixed')])
            print('average counts reuse/from_c/strict/joint',*[sum(r[k] for r in a)/32 for k in ['reuse','from_c','strict','joint']])
            if role=='R':
                for sid,i in sorted(confirmed):
                    v=[r for r in a if r['stream']==sid and r['repeat']==i]
                    print(sid,i,'used,strict,strict+fixed,mean,fixed',sum(r['from_c'] for r in v),sum(r['strict'] for r in v),
                          sum(r['strict']*win(r['chosen'],r['fixed']) for r in v),mean(r['chosen'] for r in v),v[0]['fixed'])
