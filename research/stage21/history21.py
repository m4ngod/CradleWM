"""Development replay of C given original observations and the pre-visit Stage 19 memory."""
from base21 import *
from learner21 import Agent,lookup,old
from run21 import reset_nodes
from copy import deepcopy
from independent import fit as identify

def hist(v):
    sid=v['stream'];c,g=sid;g=int(g)
    path=P/'history'/'obs'
    with np.load(path/(sid+'.npz')) as z:r,u,y=[z['6'+k] for k in 'ruy']
    assert len(u)==12
    before=(path/(sid+'.json')).read_text('utf8')
    a=Agent()
    a.controller=old.Agent.restore(before)
    a.clock=6
    w,opts,menu,log=a.update(r,u,y)
    assert len(u)==12 and len(menu)>=1
    new=[q for q in opts if q.action=='create']
    arms={'chosen':w,'stage19':opts[0],'sysid':identify(u,y,r),'proposed':lookup(new)}
    if w.action=='create':
        clean=deepcopy(w.m);clean.nodes=reset_nodes(w.m.nodes)
        arms['instant']=fit(r,u,y,clean.nodes,w.m.style,True)
    row=dict(stream=sid,panel=c,choice=w.name,old_count=len(menu),action=w.action,
        test_threshold=v['threshold'],operator=key(w.m.nodes) if w.action=='create' else '')
    dev=importlib.import_module('history.panel_'+c).make(g)[6]
    for h in [8,32]:
        t=np.random.default_rng([192380,ord(c),g,6,91,h]).uniform(-1,1,(128,h,2))
        predictions={k:m.rollout(t)[:,-1] for k,m in arms.items()}
        if h==8:
            prev=[q.m.rollout(t)[:,-1] for q in menu]
            cand=[q.rollout(t)[:,-1] for q in new]
            if w.action=='create':predictions['clear']=clean.rollout(t,True)[:,-1]
        truth=dev(t)
        for k,z in predictions.items():row[k+str(h)]=mae(z,truth)
        assert abs(row['stage19'+str(h)]-float(v['cwm'+str(h)]))<1.e-9
        if h==8:
            b=line(truth)
            assert abs(b-float(v['threshold']))<1e-9
            a0=min(mae(x,truth) for x in prev)
            assert abs(a0-min(float(v['old']),float(v['best_new'])))<1e-9
            gains=[mae(x,truth) for x in cand]
            i=np.argmin(gains)
            e=row['chosen8']
            passnum=int(w.action=='create' and a0>b>=e and win(e,a0))
            row.update(old_best=a0,new_best=gains[i],best_method=new[i].name,
                possible=int(a0>b>=gains[i] and win(gains[i],a0)),numeric=passnum,
                verified=passnum and win(e,row['clear8'],row['instant8'],row['sysid8']))
    return row,log
if __name__=='__main__':
    with ProcessPoolExecutor(10) as p:jobs=list(p.map(hist,read(P/'history/old.csv')))
    data=[q[0] for q in jobs]
    save(P/'results/history.csv',data)
    (P/'results/history.jsonl').write_text(''.join(dump(dict(stream=r['stream'],**log))+'\n' for r,log in jobs),encoding='utf8')
    for c in ['a','b','c','d','abcd']:
        rows=[r for r in data if r['panel'] in c]
        print(c,len(rows),sum(x['old_count'] for x in rows),[round(mean(r[k] for r in rows),5) for k in ['stage198','old_best','sysid8','new_best','chosen8','chosen32']],
            [sum(r[k] for r in rows) for k in ['possible','numeric','verified']])
        if len(c)==1:
            for r in rows:print(r['stream'],r['choice'],round(r['chosen8'],3),r['best_method'],round(r['new_best'],3),r['verified'])
