"""Validate a distribution against all preregistered computations, without access to the private logs."""
from run import *
import tempfile,recall
def read(k):
    with (P/'results'/(k+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def compare(vals,ref):
    assert len(vals)==len(ref)
    for a,b in zip(vals,ref):
        assert a.keys()==b.keys()
        for k in a:
            if str(a[k])!=b[k]:assert abs(float(a[k])-float(b[k]))<1.e-10,(k,a[k],b[k])
def verify_all():
    verify()
    assert digest([P/'frozen.json'])['frozen.json']=='b537fc66a59cb6ff1fe0346bd70e2dc316de048dd44238cda4a2b4ad0aebc7cf'
    check=json.loads((P/'recall.json').read_text())
    assert check['hashes']==digest([P/n for n in ('RECALL.md','recall.py','frozen.json')])
    if (P/'MANIFEST.json').exists():
        m=json.loads((P/'MANIFEST.json').read_text('utf8'))
        assert digest([P/n for n in m])==m
    with tempfile.TemporaryDirectory(dir=P/'tmp') as d:
        result=stats.analyze(read('scores'),Path(d))
        for k,v in result.items():compare(v,read(k))
    rates=next(a for a in result['rates'] if a['kind']=='transfer' and a['context']=='AB')
    v=read('recall')
    means,tests=recall.summarize(v)
    compare(means,read('recall_means'));compare(tests,read('recall_tests'))
    assert len(v)==896
    for r in v:
        assert int(r['paid'])==(0 if r['arm']=='oracle' else 8)==len(set(r['queries'].split()))
    tables=json.loads((P/'results'/'operators.json').read_text('utf8'))
    source={(int(r['group']),int(r['index'])):r for r in read('acquisition')}
    assert len(tables)==16 and len(source)==224
    n=0
    for g,obj in enumerate(tables):
        bank=lex.Language()
        assert lex.fingerprint(obj['rules'])==obj['commit'] and g==obj['group']
        for j,d in enumerate(obj['devices']):
            s=source[g,j];t=lex.Primitive(d)
            assert t.id==s['op']
            if int(s['installed']):bank.add(t);n+=1
            assert obj['history'][j]==dict(index=j,count=len(bank.entries),state=bank.check())
    for q in result['flags']:
        if q['P']:assert int(source[q['group'],q['device']+8]['installed'])
    print('Verified all paired statistics and language snapshots.',n,'insertions.',rates)
if __name__=='__main__':verify_all()

