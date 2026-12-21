"""Recompute 57 paired effects and selected mechanism counts from the enclosed CSVs."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv
import numpy as np

base=Path(__file__).resolve().parents[1]
top=base/'../../research'
if not top.exists(): top=base.parent.parent
def read(stage, name):
    with (top/f'stage{stage}/results'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def count(rows,k):
    return sum(int(r[k]) for r in rows)

def check(stage,seed,m):
    sub={19:'new/',20:'main/'}.get(stage,'')
    rows=read(stage,sub+'scores.csv')
    primary=[r for r in read(stage,sub+'primary.csv') if r['lo']]
    assert len(primary)==m
    draw=np.random.default_rng(seed).integers(0,8,(20000,4,8))+np.arange(4)[None,:,None]*8
    for line in primary:
        pol=line.get('policy','three')
        h=line.get('h','8')
        arm='value' if stage==17 else line['method'] if stage==20 else 'cwm'
        comp=line.get('arm') or line.get('ref') or line['method']
        mode=line.get('reference',pol)
        if stage==19 and comp in ('fixed','random'):
            mode,comp=comp,'cwm'
        def scores(policy,name):
            dd=defaultdict(list)
            for row in rows:
                if row.get('policy',row.get('condition'))!=policy:continue
                v=int(row['visit'])
                if line.get('scope')=='late' and v<6:continue
                if (stage==18 or (stage==19 and pol=='few')) and v<2:continue
                if stage==20 and int(row['mix'])!=int(line['what']=='mixed'):continue
                y=float(row['paid'])/100 if h=='paid' else float(row['cost'] if h=='cost' else row[name+h])
                dd[row['stream']].append(y)
            assert len(dd)==32 and len(set(map(len,dd.values())))==1
            return np.array([(np.mean if stage<19 else mean)(dd[key]) for key in sorted(dd)])
        left,right=scores(pol,arm),scores(mode,comp)
        d=left-right
        lo,hi=np.quantile(d[draw].mean((1,2)),[.025/m,1-.025/m])
        fields=[line.get('new',line.get('cwm')),line.get('other',line.get('base')),line.get('delta',line.get('diff')),line['lo'],line['hi']]
        np.testing.assert_allclose([left.mean(),right.mean(),d.mean(),lo,hi],list(map(float,fields)),rtol=0,atol=1e-10)
        eps=1e-10 if stage>=19 else 0
        a=(sum(d< -eps),sum(abs(d)<=eps),sum(d>eps))
        b=tuple(int(line.get('losses' if k=='loss' else k+'s',line.get(k))) for k in ('win','tie','loss'))
        if a!=b:
            # The three earlier tables retain machine-level rounding in the sign counts.
            raise AssertionError((stage,line,a,b))
    print('Study',stage,'verified',len(primary),'planned effects, groupwise intervals and stream counts')
    return rows

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    rows={}
    for study,seed,n in [(16,16082990,8),(17,1708711,13),(18,1807351,12),(19,198233,12),(20,20211701,12)]:
        rows[study]=check(study,seed,n)
    for stage,key,expected in [(16,'strict',1),(17,'strict',59),(17,'cold_win',2)]:
        assert count([r for r in rows[stage] if r['policy']=='adaptive' and int(r['visit']) in (2,3,4)],key)==expected
    for policy,n in [('few',69),('unpaired',67),('six',21),('auto',54),('full',1)]:
        assert count([r for r in rows[18] if r['policy']==policy and r['role'] in ('state','sensor','law')],'beats_cold')==n
    visits=[r for r in rows[19] if r['policy']=='active']
    assert len(visits)==352 and sum(4+8*int(r['n']) for r in visits)==22648
    assert [count(visits,k) for k in ('chain','chain_both','confirmed','reuse','reuse_win','local_win','restored')]==[58,1,2,16,0,5,21]
    assert count(read(19,'holdout.csv'),'chain_both')==0
    hybrids=[r for r in read(19,'diagnostic.csv') if r['role']=='cross']
    assert len(hybrids)==32 and all(float(r['swap'+h])>float(r['cold'+h]) for r in hybrids for h in ('8','32'))
    visits=[r for r in rows[20] if r['condition']=='three']
    mix=[r for r in visits if int(r['mix'])]
    assert len(visits)==160 and len(mix)==64
    assert [count(mix,k) for k in ('used','exact','correct','both','strict')]==[38,29,30,4,2]
    assert count(visits,'used')==45
    assert {r['stream'] for r in mix if int(r['strict'])}=={'e1','h5'}
    wrong=[r for r in mix if int(r['used']) and not int(r['correct'])]
    assert len(wrong)==8 and count(wrong,'better')==6
    def gain(data):return sum(float(r['single8'])-float(r['cwm8']) for r in data)
    def pct(data):return 100*gain(data)/sum(float(r['single8']) for r in data)
    a,b=[r for r in mix if r['panel']=='e'],[r for r in mix if r['panel']!='e']
    fractions=[pct(mix),100*gain(a)/gain(mix),100*gain(wrong)/gain(mix),pct(b),mean(pct([r for r in mix if r['panel']==s]) for s in 'efgh')]
    np.testing.assert_allclose(fractions,[6.72,82.79,29.56,1.44,8.30],atol=.005,rtol=0)
    extra=read(20,'orders.csv')
    assert [count(extra,k) for k in ('used','receiver','driver','correct')]==[321,320,227,226]
    assert abs(mean(float(r['relative']) for r in extra)-.1142)<.00005
    print('Verified decision counts, mechanism checks and relative effects.')
