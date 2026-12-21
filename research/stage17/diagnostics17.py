"""Post-hoc frozen-candidate analysis. Test oracles are diagnostics only."""
from score17 import *
from collections import Counter
def extra(base,out):
    assert ready(base)==json.loads((out/'inputs.json').read_text())['forecasts']
    rows=read(out/'scores.csv')
    records=[];pilot=[];mechanism=[]
    for pol in POLICIES:
        for c in 'abcd':
            for g in range(8):
                sid=c+str(g)
                f=base/pol/sid
                seq=sequence(c,g)
                logs=jlines(f/'decisions.jsonl')
                snaps=observed_memory(jlines(f/'snapshots.jsonl'),logs)
                xs=[s for s in rows if s['policy']==pol and s['stream']==sid]
                for k,x in enumerate(xs):
                    assert k==int(x['visit'])
                    d=logs[k]
                    q=d['choices']['value']['choice']
                    src=q['parents']
                    t=test_actions(d['seed'])[0];truth=seq[k](t)
                    tag=dict(policy=pol,stream=sid,visit=k)
                    w=Unit.restore(d['model'])
                    inherited=False
                    if src and q['action'] in ('state','sensor','law'):
                        par=logs[src[0]]['model']
                        inherited=bool(par['ex']) and par['ex']==w.ex
                    legacy=d['legacy']
                    legacy_loc=int(k in [2,3,4] and legacy['action']=={2:'state',3:'sensor',4:'law'}[k]
                        and legacy['parents']==[0] and (k!=3 or legacy['row']==int(x['probe'])))
                    mechanism.append(dict(**tag,method=x['action'],source=x['source'],carried_expression=int(inherited),
                            located_carried=int(inherited)*int(x['located']),legacy_action=legacy['action'],
                            legacy_source_match=legacy_loc,depth=max([depth(e) for e in w.ex]+[0]),
                            useful=int(x['useful']),program=encode([structure(e) for e in w.ex])))
                    with np.load(f/('forecasts%d.npz'%k)) as z:
                        losses=abs(z['shortlist']-truth).mean((1,2))
                    for how in ('graft','patch','join','program','correct_join','correct_cross'):
                        def fit(p):
                            if how=='correct_join':return p['action']=='join' and p['parents']==[0,2,3,4] and k==5 and all(int(a['located']) for a in xs[2:5])
                            if how=='correct_cross':return p['action']=='cross' and p['parents']==[0,1] and k==8
                            return p['action']==how
                        subset=[i for i,p in enumerate(d['proposals']) if fit(p['info'])]
                        if not subset:continue
                        j=min(subset,key=lambda i:losses[i])
                        p=d['proposals'][j]
                        err=float(losses[j])
                        ref=min(float(x['value8']),float(x['cold8']))
                        records.append(dict(**tag,operation=how,available=len(subset),best=err,
                            beats_both=win(err,ref),deployed=int(fit(q)),selected_mae=x['value8'],
                            best_source=encode(p['info']['parents'])))
                    if k==7:
                        with np.load(f/'traces.npz') as z:first=z['y'][k,0]
                        for arm in ('value','fifo','lru','diverse'):
                            chosen=min(snaps[k-1][arm],key=lambda b:mae(np.asarray(b['pilot'])[0],first))
                            retrieved=Unit.restore(chosen['m'])
                            err=mae(retrieved.rollout(t)[:,-1],truth)
                            if arm=='value':assert abs(err-float(x['fast8']))<1e-8
                            pilot.append(dict(**tag,arm=arm,source=chosen['i'],target=g%2,
                                exact=int(retrieved.keys()==logs[g%2]['choices'][arm]['choice']['keys']),
                                error=err,full_error=x[arm+'8']))
    for title,data in [('opportunity',records),('pilot',pilot),('structures',mechanism)]:write(out/(title+'.csv'),data)
    for pol in POLICIES:
        print(pol)
        for how in ('graft','patch','join','program','correct_join','correct_cross'):
            sub=[s for s in records if s['policy']==pol and s['operation']==how]
            print(how,len(sub),sum(s['deployed'] for s in sub),sum(s['beats_both'] for s in sub))
        for arm in ('value','fifo','lru','diverse'):
            sub=[s for s in pilot if s['policy']==pol and s['arm']==arm]
            print(arm,sum(x['exact'] for x in sub),round(np.mean([x['error'] for x in sub]),4))
        print('inherited',*[sum(x[k] for x in mechanism if x['policy']==pol) for k in
             ('carried_expression','located_carried','legacy_source_match')])
if __name__=='__main__':
    extra(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

