"""Exploratory contrasts registered separately from the sealed primary tables.
Use one common, observed three-trace history for all within-visit comparisons.
"""
from score20 import *
from learner20 import *
from copy import deepcopy

def decide(a,r,u,y):
    a=deepcopy(a)
    w=a.learn(r,u,y)
    return a

def detailed(a):
    arms=dict(cwm=a.pick,**a.ctrl)
    if a.pick.name in PAIR:
        arms['drop_r'],arms['drop_d']=[a.reject[j] for j in a.pick.src]
    else:arms['drop_r']=arms['drop_d']=a.pick
    return arms

def extra_probe(a,pool,u):
    # No device labels: challenge the best alternatives for the response
    # source and for the driver, and compare with the single-source fit.
    ranking=sorted(a.pairs,key=lambda w:w.risk)
    front=ranking[0]
    chosen=[a.ctrl['single'],front]
    for side in (0,1):
        chosen.append(next(v for v in ranking if v.src[side]!=front.src[side]))
    pred=np.stack([v.rollout(pool) for v in chosen])
    risk=np.array([v.risk for v in chosen])
    ids,diag=old.choose(pool,u,pred,risk,1)
    return [0,diag['steps'][0]['coverage_choice'],ids[0]]

def sample(f,cmd,noise):
    return np.stack([f(cmd[None,:j])[0] for j in range(1,9)])+noise

def run_probe(sid):
    c,g=sid[0],int(sid[1])
    seq=curriculum(c,g)
    path=P/'evidence'/'three'/sid
    logs=[json.loads(s) for s in (path/'log.jsonl').read_text(encoding='utf8').splitlines()]
    plain=importlib.import_module('paired.plain_'+c).make(g)[5]
    learner=CradleWM()
    out=[]
    with np.load(path/'obs.npz',allow_pickle=False) as z:
        for k,(role,f) in enumerate(seq):
            r,u,y=[z[str(k)+v] for v in 'ruy']
            before=deepcopy(learner)
            orig=learner.learn(r,u,y)
            assert encode(orig.meta())==encode(logs[k]['chosen'])
            if k<4:continue
            models=detailed(learner)
            models['sysid']=Choice('sysid',(),independent(u,y,r),0.)
            pool=sd([203722,ord(c),g,k]).uniform(-1,1,(48,8,2))
            noise=sd([203723,ord(c),g,k]).normal(0,.06,(8,5))
            ids=extra_probe(learner,pool,u)
            attempts={'cwm':learner}
            for lab,j in zip(('random4','cover4','active4'),ids):
                yy=sample(f,pool[j],noise)
                update=decide(before,r,np.concatenate([u,pool[j:j+1]]),np.concatenate([y,yy[None]]))
                attempts[lab]=update
                models[lab]=update.pick
                models[lab+'_single']=update.ctrl['single']
            mix=role in ('ab','cd')
            # Time to reveal labels to the *auditor* only. All three policy
            # variants and all decisions in the original run are closed.
            src=tuple(next(i for i,(p,_) in enumerate(seq) if p==key) for key in role) if mix else ()
            if mix:
                true=[q for q in learner.pairs if q.src==src]
                for q in true:models['true_'+q.name]=q
                models['true_cv']=competition(true)
            if role=='cd':
                rr,uu,yy=measure(plain,[200538,ord(c),g,k,0],3)
                np.testing.assert_array_equal(uu,u)
                np.testing.assert_array_equal(rr,r)
                counter=decide(before,rr,uu,yy)
                attempts['plain']=counter
                models['plain']=counter.pick
                models['plain_single']=counter.ctrl['single']
                models['plain_bridge']=next(v for v in counter.pairs if v.src==src and v.name=='bridge')
                models['plain_raw']=next(v for v in counter.pairs if v.src==src and v.name=='raw')
            test=sd([203724,ord(c),g,k]).uniform(-1,1,(4096,8,2))
            truth=f(test)
            if role=='cd':plain_truth=plain(test)
            item=dict(stream=sid,visit=k,role=role,ids=','.join(map(str,ids)),mix=int(mix))
            for lab,a in attempts.items():
                used=a.pick.name in PAIR
                tags=[seq[idx][0] for idx in a.pick.src]
                item[lab+'_method']=a.pick.name
                item[lab+'_origin']=','.join(tags)
                item[lab+'_used']=int(used)
                item[lab+'_correct']=int(used and mix and identity(tags[0],g)[0]==role[0] and identity(tags[1],g)[1]==role[1])
            cache={}
            for lab,v in models.items():
                if id(v.model) not in cache:
                    cache[id(v.model)]=np.concatenate([v.rollout(b)[:,-1] for b in np.split(test,8)])
                item[lab]=mae(cache[id(v.model)],plain_truth if lab.startswith('plain') else truth)
            if mix:
                item['best_true']=min(item['true_'+a] for a in PAIR)
                item['strict']=item['cwm_correct']*strict(item['cwm'],*[item[v] for v in
                              ('single','stage19','cold','either','sysid','direct','drop_r','drop_d')])
                item['true_cv_method']=models['true_cv'].name
            out.append(item)
    return out

def analyze(rows):
    for t in ('ab','cd','mix','other'):
        a=[r for r in rows if r['role']==t or (t=='mix' and r['mix']) or (t=='other' and not r['mix'])]
        print(t,len(a))
        for b in ('cwm','single','random4','cover4','active4','plain','plain_single','plain_bridge','plain_raw',
                  'true_bridge','true_raw','true_wire','true_cv','best_true'):
            if all(b in x for x in a):
                print(b,round(mean(x[b] for x in a),6),*(sum(x[b+l] for x in a) for l in ('_used','_correct') if b+l in a[0]))
        if t=='mix':
            for key in ['correct','wrong','skip']:
                cases=[r for r in a if ('correct' if r['cwm_correct'] else 'wrong' if r['cwm_used'] else 'skip')==key]
                print(key,len(cases),'true_cv or upper bound better',*[sum(r[q]<r['cwm']-1e-9 for r in cases) for q in ('true_cv','best_true')])
            print('strict',[(r['stream'],r['role']) for r in a if r['strict']])
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows=[r for block in pool.map(run_probe,[c+str(i) for c in 'efgh' for i in range(8)]) for r in block]
    target=P/'results'/'probes.csv'
    analyze(rows)
    if target.exists():
        from check20 import compare
        saved=read(target)
        assert set(saved[0])==set().union(*(r.keys() for r in rows))
        compare(saved,[{k:r.get(k,'') for k in saved[0]} for r in rows])
        print('PASS exploratory replay')
    else:write(target,rows)

