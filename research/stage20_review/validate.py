"""Check scheduled contrasts, source identity, unchanged rules and historical counts."""
from replicate import *
from collections import Counter

def groups():
    out=D/'results'
    frozen=json.loads((out/'design.json').read_text('utf8'))
    assert frozen==files()
    rows=read(out/'new_scores.csv')
    ref=read(out/'contrasts.csv')
    assert len(rows)==480 and len(ref)==5
    assert len({(z['condition'],z['stream'],z['role']) for z in rows})==480
    wins=defaultdict(set)
    more=defaultdict(set)
    for r in rows:
        g=int(r['stream'][1:])
        role=r['role']
        names=r['origins'].split(',')
        paired=r['method'] in ('bridge','wire','raw')
        hit=int(role in ['ab','cd'] and paired and identity(names[0],g)[0]==role[0] and identity(names[1],g)[1]==role[1])
        assert hit==int(r['correct'])
        if r['method']!='bridge':
            assert abs(float(r['cwm8'])-float(r['rewire8']))<1e-10
        refs=[float(r[k+'8']) for k in ('single','stage19','cold','either','sysid','direct','drop_r','drop_d')]
        better=lambda baseline:float(r['cwm8'])<=.9*baseline and baseline-float(r['cwm8'])>=.05-1e-12
        passed=hit and all(map(better,refs))
        assert passed==int(r['strict'])
        if passed:
            wins[r['condition']].add((r['stream'],role))
            if better(float(r['rewire8'])):more[r['condition']].add((r['stream'],role))
    for row in [wins,more]:
        print('strict',row,'repeat',row['three']&row['replica'])
    seed=np.random.default_rng(216873).integers(0,16,size=(50000,3,16))
    for res in ref:
        key,base=res['method'],res['base']
        streams=defaultdict(list)
        for r in rows:
            if r['mix']==res['mixed']:streams[r['stream']].append(float(r[key])-float(r[base]))
        assert len(streams)==48 and all(len(v)==(4 if res['mixed']=='1' else 6) for v in streams.values())
        d=np.array([[mean(streams[c+str(i)]) for i in range(16)] for c in 'ijk'])
        draws=np.array([d[t,seed[:,t,:]].mean(1) for t in range(3)]).mean(0)
        np.testing.assert_allclose([d.mean(),*np.percentile(draws,[.5,99.5])],[float(res[k]) for k in ('diff','lo','hi')],atol=1e-12,rtol=0)
    print('paired intervals independently reproduced')
    exclusions=[]
    for fam in ('ijk','ij','ik','jk','i','j','k'):
        for base in ('single8','rewire8','perturbed8'):
            x=[q for q in read(out/'matched.csv') if q['mix']=='1' and q['panel'] in fam]
            g=np.array([[mean(float(z['cwm8'])-float(z[base]) for z in x if z['stream']==c+str(i)) for i in range(16)] for c in fam])
            diffs=np.array([g[t,seed[:,t,:]].mean(1) for t in range(len(fam))]).mean(0)
            lo,hi=np.percentile(diffs,[2.5,97.5])
            pct=100*(1-sum(float(v['cwm8']) for v in x)/sum(float(v[base]) for v in x))
            exclusions.append(dict(family=fam,ref=base,n_streams=len(fam)*16,delta=g.mean(),pct=pct,exploratory_lo=lo,exploratory_hi=hi))
    write(out/'sensitivity.csv',exclusions)
    print((out/'sensitivity.csv').read_text())
    print('share transmission',100*(float(ref[1]['k'])/3)/float(ref[1]['diff']))
    for fam in ['ijk','i','j','k']:
        for role in ('ab','cd'):
            x=[r for r in rows if r['panel'] in fam and r['role']==role]
            print(fam,role,'choice',Counter(v['method'] for v in x),'success',sum(int(z['strict']) for z in x),'gain vs rewire',mean(float(v['rewire8'])-float(v['cwm8']) for v in x))
if __name__=='__main__':
    from collections import defaultdict
    groups()
