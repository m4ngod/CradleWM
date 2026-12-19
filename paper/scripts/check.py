"""Validate the release and recount central comparisons from aggregate files."""
from pathlib import Path
import hashlib,csv
from collections import Counter
p=Path(__file__).resolve().parents[1]
if not __debug__:raise RuntimeError("Keep assertions enabled")
for row in (p/'SHA256SUMS').read_text().splitlines():
    digest,name=row.split('  ',1)
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
def rows(n):
    with (p/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def get(n,**kw):
    result=[r for r in rows(n) if all(r[k]==v for k,v in kw.items())]
    assert len(result)==1
    return result[0]
for f in (p/'evidence'/'stage10').glob('*.csv'):
    assert f.read_bytes()==(p/'stage10'/'out'/f.name).read_bytes()
for arm,target in [('v9',125),('grow',211),('gp',209),('full',366)]:
    r=[d for d in rows('stage10/out/frontier.csv') if d['law']=='all' and d['arm']==arm]
    assert sum(int(d['recovery']) for d in r)==target and sum(int(d['n']) for d in r)==384
for arm,hits in [('v9',534),('grow',629),('gp',617),('full',809),('simulator',843)]:
    q=get('stage10/out/control.csv',law='all',arm=arm,metric='within')
    assert round(896*float(q['mean']))==hits
for f,n,field,wins in [('stage10/out/pairs.csv',12,'high',9),('stage10/out/control_pairs.csv',3,'high',3),
                       ('stage10/out/frontier_pairs.csv',12,'high',12),('retest/reference/contrasts.csv',8,'hi',4)]:
    selected=[q for q in rows(f) if q['correction']==str(n)]
    assert len(selected)==n and sum(float(q[field])<0 for q in selected)==wins,f
for arm,expect in [('full',127),('program',127),('generic',31)]:
    assert int(get('ablate/site_means.csv',role='target',arm=arm)['recovery'])==expect
for suite,n in zip(('composition','sealed9','hidden','rare'),(126,64,86,1)):
    x=get('retest/reference/retention.csv',suite=suite,law='all',arm='full')
    assert int(x['recovered'])==n
assert len(rows('replay/replay.csv'))==4 and len(rows('replay/intervals.csv'))==2
for domain,matched,direct in [('familiar',25.7,28.1),('latched',42.6,45.4),('dahl',76.9,90.0)]:
    def mae(method):
        return float(get('evidence/historical/brakes.csv',study='validation',domain=domain,
                         group='memory',release='all',method=method)['mae_mm'])
    for method,expected in [('jepa_gp',matched),('jepa',direct)]:
        assert round(100*(1-mae('bounded')/mae(method)),1)==expected,(domain,method)
for domain,expect in [('source',(.269,.386,82.1,-.117,-.128,-.107)),
                      ('target',(2.219,1.419,49.4,.800,.756,.845))]:
    a,b,c=(get('matched/means.csv',domain=domain,arm=arm) for arm in ('generic','uniform63','program'))
    assert all(int(d['n'])==128 for d in [a,b,c])
    for d in [a,c]:
        ref=get('ablate/site_means.csv',role=domain,arm=d['arm'])
        assert abs(float(d['mae'])-float(ref['mae']))<1e-8
        assert round(128*float(d['rate']))==int(ref['recovery'])
    diff=get('matched/gains.csv',domain=domain,contrast='generic_minus_uniform63')
    assert abs(float(a['mae'])-float(b['mae'])-float(diff['mae_gain']))<2e-9
    result=(round(float(a['mae']),3),round(float(b['mae']),3),round(100*float(b['rate']),1),
            *(round(float(diff[f]),3) for f in ('mae_gain','low','high')))
    assert result==expect,(domain,result)
print('File digests and key table checks passed.')
