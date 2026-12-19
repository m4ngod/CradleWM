from pathlib import Path
import csv, json
import numpy as np
P=Path(__file__).resolve().parent
R=P/'results'
def write(dest,values):
    with dest.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
def read(name):
    with (R/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def mean(rows,k):return float(np.mean([float(t[k]) for t in rows]))
def contrast(a,b,n,seed):
    d=np.asarray(a)-np.asarray(b); assert d.shape==(16,)
    ix=np.random.default_rng(seed).integers(0,16,size=(20000,16))
    low,high=np.quantile(d[ix].mean(1),[.025/n,1-.025/n])
    return dict(left=np.mean(a),right=np.mean(b),delta=d.mean(),lo=low,hi=high,better=int(high<0))
def analyze(main,events):
    primary=[];value=[];table=[]
    regular=[r for r in main if int(r['family'])!=3]
    for arm in ('gru','suffix','one','two'):
        def vector(key):return [mean([q for q in regular if int(q['group'])==g],key) for g in range(16)]
        primary.append(dict(against=arm,**contrast(vector('program'),vector(arm),4,13230)))
    for scenario in ('change','uniform'):
        streams={(m,g):[] for g in range(16) for m in ('value','frequency','recent','empty')}
        for row in events:
            if row['scheme']==scenario:streams[row['method'],int(row['group'])].append(row)
        assert all(len(q)==120 for q in streams.values())
        def series(m,k):return [mean(streams[m,g],k) for g in range(16)]
        for arm in ('value','frequency','recent','empty'):
            table.append(dict(scheme=scenario,method=arm,**{k:np.mean(series(arm,k)) for k in ('calls','actions','hit','error')}))
            if arm=='value':continue
            result=contrast(series('value','calls'),series(arm,'calls'),6,131001)
            d=np.mean(series('value','error'))-np.mean(series(arm,'error'))
            value.append(dict(scheme=scenario,against=arm,**result,extra_error=d,useful=int(result['better'] and d<=.01)))
    return {'primary':primary,'costs':table,'value':value}

