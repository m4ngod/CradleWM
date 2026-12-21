"""Exploratory per-visit replay: add 3 held-out trajectories (12 in sensitivity analysis).
No model refit, no source labels for selection, no feedback to the stream.
Uses the fixed models from the 3 original observations, including the old winner.
"""
from run21 import *
from learner21 import models

def pick(scores,metrics):
    # No role, simulator, cost, error on clean tests or original source ID used to choose.
    return min(scores,key=lambda v:metrics[v['name']])

def collect(job):
    root,c,g,rep=job
    sid=c+str(g)
    path=root/(sid+'_'+str(rep))
    records=[json.loads(s) for s in (path/'log.jsonl').read_text('utf8').splitlines()]
    oldagent=old.Agent()
    out=[]
    with np.load(path/'obs.npz') as z,np.load(path/'pred.npz') as seal:
        for k,(role,device) in enumerate(curriculum(c,g)):
            r,u,y=[z[str(k)+a] for a in 'ruy']
            log=records[k]
            assert key([r,u,y])==log['obs'] and key(oldagent.record())==log['before']
            previous,menu,_=oldagent.update(old.Case(r,u,y))
            assert key(oldagent.record())==log['after']
            oldagent=old.Agent.restore(old.encode(oldagent.record()))
            if k<3:continue
            reg=models(r,u,y,log['candidates'])
            reg[previous.action]=previous.m
            scores=log['scores']
            assert set(reg)=={v['name'] for v in scores}
            local=old.select([q for q in menu if q.action in old.LOCAL]).m
            rng=np.random.default_rng([219106,ord(c),g,rep,k])
            x=rng.uniform(-1,1,(12,8,2))
            target=np.stack([device(x[:,:step]) for step in range(1,9)],axis=1)+rng.normal(0,.06,(12,8,5))
            forecasts={name:m.rollout(x) for name,m in reg.items()}
            predlocal=local.rollout(x)
            for extra in [3,12]:
                measure=lambda pred:risk(pred[:extra],target[:extra])
                values={name:measure(t) for name,t in forecasts.items()}
                v=pick(scores,values)
                noreuse=pick([q for q in scores if q['action']!='reuse'],values)
                fresh=pick([q for q in scores if q['action']=='create'],values)
                cold=local if measure(predlocal)<=values[fresh['name']] else reg[fresh['name']]
                chosen=reg[v['name']]
                test=probes(c,g,rep,k,8)
                outcome=device(test)
                score=lambda model:mae(model.rollout(test)[:,-1],outcome)
                original=log['selected']['name']
                assert abs(score(reg[original])-mae(seal[str(k)+'_chosen8'],outcome))<1.e-9
                e=score(chosen);b=score(reg[noreuse['name']]);d=score(cold)
                cleared=e
                if v['action']=='reuse':
                    assert key(chosen.nodes)==records[v['src']]['op_hash']
                    clear=deepcopy(chosen);clear.nodes=reset_nodes(chosen.nodes);clear.instant=True
                    cleared=score(clear)
                same=int(v['action']=='reuse' and v['src']==1)
                out.append(dict(stream=sid,role=role,repeat=rep,extra=extra,old_name=original,
                    original=score(reg[original]),original_noreuse=mae(seal[str(k)+'_noreuse8'],outcome),
                    chosen_name=v['name'],chosen=e,noreuse=b,cold=d,cleared=cleared,
                    reuse=int(v['action']=='reuse'),from_c=same,strict=int(role=='R' and same and win(e,b,d,cleared))))
    return out

if __name__=='__main__':
    verify()
    root=P/'runs'
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root)
    with ProcessPoolExecutor(8) as pool:out=[r for a in pool.map(collect,jobs(root)) for r in a]
    assert len(out)==256 and len({(r['stream'],r['repeat'],r['role'],r['extra']) for r in out})==256
    confirmed={(r['stream'],int(r['repeat'])) for r in read(P/'results/main/scores.csv') if r['role']=='C' and int(r['confirmed'])}
    for r in out:r['joint']=int(r['strict'] and (r['stream'],r['repeat']) in confirmed)
    save(P/'results/validation.csv',out)
    for n in [3,12]:
        for role in 'RN':
            a=[r for r in out if r['extra']==n and r['role']==role]
            print(n,role,'means original no-use selected no-use',*[round(mean(r[k] for r in a),6) for k in ('original','original_noreuse','chosen','noreuse')])
            print('reuse/from_c/strict/joint',*[sum(r[k] for r in a) for k in ['reuse','from_c','strict','joint']])
            print([(r['stream'],r['repeat'],r['joint']) for r in a if r['strict']])
            if role=='R':
                for r in a:
                    if (r['stream'],r['repeat']) in confirmed:print(r)
