"""Offline descriptive checks named in EVIDENCE.md. Reconstruct without changing a predictor."""
from run import *
from collections import defaultdict
from itertools import permutations

def write(name,rows):
    if not rows:return
    with (P/'results'/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def asmae(pred,truth):return np.abs(pred-truth).mean()
def screen():
    validate()
    from exam import make
    logs=[];scores=[];calls=[];checklist=[];names=[]
    for g in range(16):
        d=json.loads((P/'private'/f'group{g:02d}.json').read_text('utf8'))
        logs+=d['logs'];scores+=d['rows']
    R={(q['group'],q['family'],q['role'],q['policy'],q['arm']):q for q in scores}
    L={(q['group'],q['family'],q['role'],q['policy']):q for q in logs}
    assert len(L)==512 and len(R)==len(scores)
    probes=np.random.default_rng(551010).uniform(-1,1,(127,8,3))
    for g in range(16):
        for j,(family,kind,src,dst) in enumerate(make(g)):
            for role,sensor in [('source',src),('target',dst)]:
                rng=np.random.default_rng([11734016,g,j,int(role=='target')])
                X=rng.uniform(-1.,1.,(464,8,3));noise=rng.normal(0,.35*np.sqrt(2),208)
                rx=X[192:208];tx=X[208:];y=sensor(tx);ry=sensor(rx)+noise[192:208]
                for p in ('shared','active'):
                    key=(g,family,role,p)
                    a=L[key];ds=dict(group=g,family=family,kind=kind,role=role,policy=p)
                    ids=a['ids']
                    assert len(set(ids))==len(ids)==48 and 0<=min(ids) and max(ids)<192
                    assert p!='shared' or ids==list(range(48))
                    assert a['x_digest']==hasharray(X) and a['test_truth']==hasharray(y)
                    assert np.allclose(sensor(X[ids])+noise[ids],a['observations'],rtol=0,atol=1e-10)
                    assert np.allclose(ry,a['review'],rtol=0,atol=1e-10)
                    pending={k:np.array(v) for k,v in a['review_predictions'].items()}
                    b=pending['old'] if a['base_nonzero'] else np.zeros(16)
                    assert a['base_nonzero']==learner.incumbent.duel(pending['old'],np.zeros(16),ry)
                    assert a['won']=={k:learner.incumbent.duel(v,b,ry) for k,v in pending.items()}
                    def row(k):return R[key+(k,)]
                    def mae(k):return row(k)['mae']
                    def verify(q,arm,raw=None):
                        assert np.allclose(q.predict(rx),pending[arm],rtol=0,atol=1e-10)
                        z=q.predict(tx);v=asmae(z,y)
                        if raw:assert abs(v-mae(raw))<1.e-9
                        if a['won'][arm]:assert abs(v-mae(arm))<1.e-9
                        return v
                    graph=invent.Rule.load(a['graph'])
                    test=verify(graph,'scratch','raw_s' if p=='shared' else None)
                    verify(houdini.restore(a['houdini']),'houdini','raw_h' if p=='shared' else None)
                    nom=a['gate']['propose'];alarm=a['gate']['alarm']
                    assert row('cwm')['prediction']==row('scratch' if nom else 'old')['prediction']
                    assert pending['cwm'].tolist()==pending['scratch' if nom else 'old'].tolist()
                    deployed=a['deployed_instruction'] is not None
                    fork=a['graph']['fork']
                    assert deployed==bool(fork and nom and a['won']['cwm'])
                    if p=='shared':
                        for k in ('rewired','serial','shuffle'):verify(invent.Rule.load(a[k]),k)
                        if role=='target':
                            for k in ('h_reuse','h_wrong'):verify(houdini.restore(a[k]),k)
                            for k,k2 in [('reuse','onlyreuse'),('wrong','onlywrong')]:
                                if a[k]['available']:verify(invent.Rule.load(a[k]['call']),k2)
                            for k in ('install','install_wrong'):
                                if a[k]:verify(invent.Rule.load(a[k]),k)
                    checklist.append(dict(**ds,alarm=int(alarm),propose=int(nom),win=int(a['won']['cwm']),
                         syntactic=int(fork),instruction=int(deployed),standalone=int(a['deposited'][0]),
                         neural=int(a['deposited'][1]),gain=mae('old')-mae('cwm'),
                         helped=int(mae('cwm')<mae('old')-1.e-9),hurt=int(mae('cwm')>mae('old')+1.e-9),
                         raw_better=int(test<mae('old')-1.e-9),miss=int(test<mae('old')-1.e-9 and not nom),
                         attempted=int(a['won']['scratch']),lost=int(a['won']['scratch'] and not nom),
                         accepted_h=int(a['won']['houdini']),h_gain=mae('old')-mae('houdini')))
                    if p=='shared' and deployed:
                        names.append(dict(**ds,program=' + '.join(a['graph']['programs']),
                            test_gain=mae('old')-mae('cwm'),old=mae('old'),cwm=mae('cwm'),
                            rewired=mae('rewired'),serial=mae('serial'),prefix=a['gate']['rmse'],
                            prefix_new=a['gate']['forecast_error']))
                    if p!='shared' or role!='target' or a['install'] is None:continue
                    par=L[g,family,'source','shared']
                    mod=invent.Rule.load(par['deployed_instruction'])
                    st=invent.Rule.load(par['graph'])
                    avail={invent.rebind(t,o) for o in permutations(range(3)) for t in mod.body}
                    direct={(invent.rebind(t,o),h) for t,h in zip(st.body,st.heads)
                                   if invent.signature(t) for o in permutations(range(3))}
                    target=invent.Rule.load(a['install'])
                    new=[(t,h) not in direct for t,h in zip(target.body,target.heads)]
                    assert all(t in avail or t[1] in avail for t in target.body)
                    vals=invent.heads(np.stack([invent.compute(t,tx,{}) for t in target.body]))
                    contribution=vals[np.arange(len(vals)),target.heads]*np.array(target.beta)[:,None]
                    rm=target.predict(tx)-contribution[np.array(new)].sum(0)
                    # Numerical screen against any source readout under the six bindings.
                    memo={};keys=list(direct)
                    pool=invent.unit(np.stack([invent.heads(invent.compute(t,probes,memo)[None])[0,h] for t,h in keys]))
                    changed=[h for h,z in enumerate(new) if z]
                    novel=[]
                    for i in changed:
                        v=invent.heads(invent.compute(target.body[i],probes,memo)[None])[0,target.heads[i]]
                        novel.append(np.std(v)>1.e-8 and np.max(abs(pool@invent.unit(v)))<.999999)
                    cold=mae('cwm');proposed=asmae(target.predict(tx),y)
                    calls.append(dict(group=g,family=family,kind=kind,adopt=int(a['won']['install']),
                         changed=int(any(new)),probe=int(any(novel)),cold=cold,off=asmae(rm,y),
                         candidate=proposed,install=mae('install'),wrong=mae('install_wrong'),
                         source=' + '.join(par['graph']['programs']),caller=' + '.join(a['install']['programs'])))
    write('decisions.csv',checklist);write('instructions.csv',names);write('calls.csv',calls)
    print('checked',len(L),len(R),len(names),len(calls))
    summary=[]
    for p in ('shared','active'):
        for role in ('source','target'):
            for scope in ('novel','signal','familiar','recombine','joint','null','hidden'):
                records=[a for a in checklist if a['policy']==p and a['role']==role and
                     (a['kind']==scope or scope=='novel' and a['kind'] in ('recombine','joint')
                      or scope=='signal' and a['kind'] in ('recombine','joint','familiar'))]
                s={k:sum(r[k] for r in records) for k in list(records[0])[5:]}
                summary.append(dict(policy=p,role=role,scope=scope,n=len(records),**s))
    write('gates.csv',summary)
    print('replayed review comparisons and exported models, observations and test histories')
if __name__=='__main__':screen()
