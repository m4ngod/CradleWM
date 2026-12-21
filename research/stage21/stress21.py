"""Retrospective fixed-model stress test. No feedback into the sealed run."""
from run21 import *
from score21 import evaluate
from learner21 import models
from collections import Counter

class Simple:
    """Same filtered drives, no learned switch, saturation after filtering, or node coupling.
    Four smooth/piecewise-polynomial readouts per level, as many as in the energy head.
    """
    def __init__(self,r,u,y,nodes):
        self.q=nodes
        self.offset=r.mean(0)
        z=y-self.offset
        self.clip=np.maximum(.8,2.2*abs(z).max((0,1)))
        x=self.features(u)
        a=np.concatenate([last(z),x],-1).reshape(len(u)*8,-1)
        reg1=np.full(a.shape[1],.068)
        reg1[:5]*=1.6
        self.w=reg(a,z.reshape(-1,5),reg1)
    def features(self,u):
        levels=execute(self.q,u)[1]
        g=[np.ones(u.shape[:2]),u[...,0],u[...,1]]
        for a in levels:
            g.extend([a*.6,abs(a)*.6,a*a*.6,a*abs(a)*.6])
        return np.stack(g,-1)
    def rollout(self,u):
        y=self.features(u)@self.w[5:]
        v=np.zeros((len(u),5))
        for i in range(u.shape[1]):
            v=np.clip(y[:,i]+v@self.w[:5],-self.clip,self.clip)
            y[:,i]=v
        return y+self.offset

def trial(job):
    root,c,g,rep=job
    sid=c+str(g)
    folder=root/(sid+'_'+str(rep))
    logs=[json.loads(s) for s in (folder/'log.jsonl').read_text('utf8').splitlines()]
    rows=[];control=old.Agent()
    with np.load(folder/'obs.npz') as z:
        for k,(role,dev) in enumerate(curriculum(c,g)):
            r,u,y=[z[str(k)+name] for name in 'ruy']
            log=logs[k]
            assert key(control.record())==log['before']
            a,menu,_=control.update(old.Case(r,u,y))
            assert key(control.record())==log['after']
            control=old.Agent.restore(old.encode(control.record()))
            if role not in ('C','R'):continue
            assert [v.m.key() for v in menu]==[v['key'] for v in log['legacy']]
            m=models(r,u,y,log['candidates'])
            scores=log['scores'];m[a.action]=a.m
            name=log['selected']['name']
            def pick(fn):return min([q for q in scores if fn(q)],key=lambda d:d['score'])['name']
            no=pick(lambda q:q['action']!='reuse')
            cold=old.select([q for q in menu if q.action in old.LOCAL])
            create=pick(lambda q:q['action']=='create')
            fresh=next(q for q in scores if q['name']==create)
            w=m[name]
            assert key(record(w))==key(log['deployed'])
            arms=dict(chosen=w,legacy=a.m,noreuse=m[no],cold=cold.m if cold.score<=fresh['score'] else m[create],
                      sysid=identify(u,y,r))
            if name!=a.action:
                reset=reset_nodes(w.nodes)
                clean=deepcopy(w);clean.nodes=reset;clean.instant=True
                arms.update(clear=clean,instant=fit(r,u,y,reset,w.style,True))
                if role=='C' and w.nodes[0]['op']!='split':arms['simple']=Simple(r,u,y,w.nodes)
            if role=='R' and 'reuse1' in log['candidates']:
                q=pick(lambda a:a['src']==1)
                arms['forced']=m[q]
                assert key(m[q].nodes)==logs[1]['op_hash']
            t=np.random.default_rng([219105,ord(c),g,rep,k]).uniform(-1,1,(4096,8,2))
            truth=dev(t)
            row=dict(stream=sid,role=role,repeat=rep,choice=name,threshold=line(truth))
            for arm,fit0 in arms.items():row[arm]=mae(fit0.rollout(t)[:,-1],truth)
            val=row['chosen']
            if role=='C':
                opts=[q.m for q in menu]+[m[q['name']] for q in scores if q['action']=='reuse']
                prior=min(mae(b.rollout(t)[:,-1],truth) for b in opts)
                row['prior']=prior
                row['confirmed']=int(log['fresh'] and prior>row['threshold']>=val and win(val,prior,row['clear'],row['instant'],row['sysid']))
            else:
                row['strict_reuse']=int(log['selected']['src']==1 and win(val,row['noreuse'],row['clear'],row['cold']))
                if 'forced' in row:row['forced_gain']=win(row['forced'],row['noreuse'],row['cold'])
            rows.append(row)
    return rows
if __name__=='__main__':
    verify()
    root=P/'runs'
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==manifest(root)
    with ProcessPoolExecutor(8) as pool:
        rows=[v for group in pool.map(trial,jobs(root)) for v in group]
    assert len(rows)==128
    save(P/'results/stress.csv',rows)
    main={(r['stream'],r['role'],int(r['repeat'])):r for r in read(P/'results/main/scores.csv')}
    for q in rows:
        a=main[q['stream'],q['role'],q['repeat']]
        if int(a['confirmed'] or 0) or int(a['transfer']) or q.get('confirmed') or q.get('strict_reuse'):print(q)
    print('reuse audit',sum('forced' in q for q in rows),sum(q.get('forced_gain',0) for q in rows))
