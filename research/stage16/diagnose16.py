"""Exploratory diagnostics on the original sealed forecasts. No model selection."""
from score16 import *
from collections import Counter

def inspect(root,results):
    assert ready(root)==json.loads((results/'inputs.json').read_text())['forecasts']
    rows=read(results/'scores.csv')
    table=[]; trees=[]
    for s in rows:
        k=int(s['visit'])
        if k not in (2,3,4,5,6,7,8):continue
        sid=s['stream']; folder=root/s['policy']/sid
        logs=jsonl(folder/'decisions.jsonl')
        seq=sequence(sid[0],int(sid[1]))
        d=logs[k]['main']
        test=test_actions(logs[k]['seed'])[0]
        true=seq[k](test)
        with np.load(folder/('forecasts%d.npz'%k)) as f:
            losses=abs(f['menu8']-true).mean((1,2))
        assert abs(min(losses)-float(s['best_menu8']))<1.e-9
        target=float(s['cold8'])
        with np.load(folder/'traces.npz') as tr:
            u=tr['u'][3]
        column=int(np.argmax(np.abs(seq[3](u)-seq[0](u)).max(0)))
        original=logs[int(sid[1])%2]['main']['selected']['keys']
        def matches(p):
            a=p['action'];src=p['parents']
            if k==2:return a=='state' and src==[0]
            if k==3:return a=='sensor' and src==[0] and p['row']==column
            if k==4:return a=='law' and src==[0]
            if k==5:
                return a=='combine' and src==[0,4,3,2] and logs[3]['main']['selected']['row']==column
            if k==6:return True
            if k==7:return a=='keep' and p['keys']==original
            if k==8:return a=='cross' and src==[0,1]
        if k==5:target=min(float(s['whole8']),float(s['whole_or_cold8']))
        if k==8:target=min(float(s[x+'8']) for x in ('no_pair','whole_or_cold','cold'))
        if k==6:
            target=MISFIT*float(s['scale'])
            assert bool(int(s['novel_success']))==(s['action']=='invent' and int(s['fresh'])>0 and
                min(losses)>target and float(s['cwm8'])<=target and bool(win(float(s['cwm8']),min(losses))))
            trees.append(dict(policy=s['policy'],stream=sid,action=s['action'],expression=json.dumps(d['new_nodes']),
                       menu=min(losses),mae=s['cwm8'],threshold=target,discovery=s['novel_success']))
        ix=[i for i,p in enumerate(d['enumerated']) if matches(p)]
        v=min(losses[ix]) if ix else None
        table.append(dict(policy=s['policy'],stream=sid,phase=k,action=s['action'],parents=s['parents'],
                choices=len(ix),menu=len(losses),best_prescribed=v,compared_with=target,
                beats_by_margin=win(v,target) if ix and k not in [6,7] else '',
                below_selected=int(v<float(s['cwm8'])-1.e-9) if ix else '',
                selected_mae=s['cwm8'],cold=s['cold8'],whole_or_cold=s['whole_or_cold8']))
    write(results/'opportunity.csv',table)
    write(results/'programs.csv',trees)
    for k in range(2,9):
        w=[x for x in table if x['phase']==k and x['policy']=='adaptive']
        v=[x for x in w if x['choices']]
        print(k, 'available',len(v),'better',sum(x['below_selected'] for x in v),'margin',sum(x['beats_by_margin'] or 0 for x in v),
              'mean',round(np.mean([x['best_prescribed'] for x in v]),4) if v else '-',
              Counter(x['action'] for x in w))
if __name__=='__main__':
    inspect(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

