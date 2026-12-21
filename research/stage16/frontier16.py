"""Post-hoc upper bounds within the frozen shortlist, not a new round of fitting."""
from score16 import *
from express16 import induction,depth
from collections import Counter

def analyze(root,out):
    assert ready(root)==json.loads((out/'inputs.json').read_text())['forecasts']
    trees=[];roots=[]
    for row in read(out/'scores.csv'):
        sid=row['stream'];folder=root/row['policy']/sid
        k=int(row['visit'])
        if k not in (0,6):continue
        seq=sequence(sid[0],int(sid[1]))
        logs=jsonl(folder/'decisions.jsonl')
        log=logs[k]['main']
        test=test_actions(logs[k]['seed'])[0]
        true=seq[k](test)
        identifier=dict(policy=row['policy'],stream=sid)
        if k==0:
            raw=jsonl(folder/'snapshots.jsonl')[0]
            models=[restore(w) for _,w in raw['roots']]
            keys=[w.keys() for w in models]
            best=min(loss(w.predict(test),true) for w in models)
            roots.append(dict(**identifier,family=row['family'],error=row['cwm8'],
                directly_editable=int(log['selected']['keys'] in keys),best_editable=best,
                **{tag(w):loss(w.predict(test),true) for w in models}))
            continue
        with np.load(folder/'traces.npz') as z:
            progs,total=induction(z['u'][k,:9],z['y'][k,:9])
        assert total==log['generated'] and len(progs)==4
        if row['family']=='program' and row['action'] in ('invent','shallow'):
            assert any(w.keys()==log['selected']['keys'] for w in progs)
        seen=set(jsonl(folder/'snapshots.jsonl')[k-1]['seen'])
        for t,w in enumerate(progs):
            is_new=any(depth(e)>1 and digest(e) not in seen for e in w.expressions)
            v=loss(w.predict(test),true)
            threshold=MISFIT*float(row['scale'])
            if w.keys()==log['selected']['keys']:
                assert abs(v-float(row['cwm8']))<1e-8
            trees.append(dict(**identifier,rank=t,tree=key(w),new=int(is_new),
                              deployed=int(w.keys()==log['selected']['keys']),threshold=threshold,mae=v,
                              menu=row['best_menu8'],pass_threshold=int(v<=threshold),
                              margin=win(v,float(row['best_menu8']))))
    write(out/'shortlist.csv',trees)
    write(out/'roots.csv',roots)
    for mode in POLICIES:
        r=[s for s in roots if s['policy']==mode]
        w=[s for s in trees if s['policy']==mode]
        assert len(r)==32 and len(w)==128
        print(mode,Counter(t['family'] for t in r),'editable hits',sum(t['directly_editable'] for t in r))
        print('means',*[float(np.mean([float(t[f]) for t in r])) for f in ('error','best_editable','direct','history')])
        print('shortlist',sum(t['pass_threshold'] for t in w),'pass,',
            len({t['stream'] for t in w if t['margin']}),'streams meeting margin,',
            sum(t['new'] for t in w),'new, best ratio',min(t['mae']/t['threshold'] for t in w))
if __name__=='__main__':analyze(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

