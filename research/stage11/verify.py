"""Reference bundle verification. Run in the freshly extracted directory."""
from run import P,digest,validate,scoring,np,csv,json
from pathlib import Path
import tempfile
def verify():
    validate()
    assert digest([P/'lock.json',P/'EVIDENCE.md'])==json.loads((P/'exam.lock').read_text('utf8'))['prior']
    if (P/'manifest.json').exists():
        entries=json.loads((P/'manifest.json').read_text('utf8'))
        assert entries==digest([P/k for k in entries])
    with (P/'results'/'objects.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    with tempfile.TemporaryDirectory(dir=P/'tmp') as d:
        score=scoring.analyze(rows,Path(d))
        for k in ('primary','secondary','overall','kinds','families'):
            ref=list(csv.DictReader((P/'results'/(k+'.csv')).open(encoding='utf8',newline='')))
            test=list(csv.DictReader((Path(d)/(k+'.csv')).open(encoding='utf8',newline='')))
            assert len(ref)==len(test)
            for a,b in zip(ref,test):
                for q in a:
                    if a[q]!=b[q]:assert abs(float(a[q])-float(b[q]))<1e-11
    from follow.study import check
    check()
    with (P/'results/b_objects.csv').open(encoding='utf8',newline='') as f:
        b=list(csv.DictReader(f))
    assert len(b)==len({(q['group'],q['family'],q['role'],q['arm']) for q in b})==2880
    ix=np.random.default_rng(110936).integers(0,32,(20000,32))
    def data(role,k):
        out=[]
        for g in range(16,48):
            values=[float(q['mae']) for q in b if int(q['group'])==g and q['kind']!='null'
                    and q['role']==role and q['arm']==k]
            assert len(values)==4
            out.append(np.mean(values))
        return np.array(out)
    with (P/'results/b_tests.csv').open(encoding='utf8',newline='') as f:
        plan=list(csv.DictReader(f))
    assert len(plan)==9
    for t in plan:
        delta=data(t['role'],t['arm'])-data(t['role'],t['reference'])
        actual=[delta.mean(),*np.quantile(delta[ix].mean(1),[.025/9,1-.025/9])]
        assert np.allclose(actual,[float(t[k]) for k in ('diff','lo','hi')],atol=1.e-11,rtol=0)
    print('Verified input locks, paired object records and A/B tests:',len(rows)+len(b))
if __name__=='__main__':verify()

