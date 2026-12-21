"""Offline validation of supplied evidence and aggregate results with NumPy."""
from score18 import *
from tempfile import TemporaryDirectory

def check():
    base=P/'evidence'
    expected=json.loads((P/'results'/'inputs.json').read_text())
    assert (expected['learner'],expected['worlds'])==verify(True)
    assert expected['predictions']==sha(base/'forecasts.lock') and expected['scorer']==sha(P/'score18.py')
    filelist=json.loads((base/'forecasts.lock').read_text())
    for name,value in filelist.items():
        if name.endswith('pred.npz'):continue
        assert sha(base/name)==value,name
    rows=read(P/'results'/'scores.csv')
    assert len(rows)==1760
    for r in rows:
        for key,z in r.items():
            if key in ('policy','panel','stream','role','stop','source','action') or z=='':continue
            try:r[key]=int(z)
            except ValueError:r[key]=float(z)
    j=0
    for root,pol,c,g in jobs(base):
        logs,snap=verify_history(root/pol/(c+str(g)),pol,c,g)
        for k,d in enumerate(logs):
            s=rows[j];j+=1
            assert s['stream']==c+str(g) and s['visit']==k and s['policy']==pol
            assert s['role']==ROLES[order(c,g)[k]] and s['n']==d['n'] and s['paid']==d['paid']
            assert s['action']==d['proposal']['action'] and d['proposal']['key']==digest(d['model'])
    with TemporaryDirectory(dir=P/'tmp') as d:
        report(rows,Path(d))
        for name in Path(d).glob('*.csv'):
            A=read(name);B=read(P/'results'/name.name)
            assert len(A)==len(B)
            for a,b in zip(A,B):
                assert a.keys()==b.keys()
                for k in a:
                    if a[k]!=b[k]:assert abs(float(a[k])-float(b[k]))<1.e-10,(k,a[k],b[k])
    print('PASS | 1760 observation prefixes, memory commitments, stopping records and aggregates')
    if len(sys.argv)>1:
        other=Path(sys.argv[1]).resolve()
        assert seal(other)==expected['predictions']
        print('PASS | forecast manifest',len(filelist))
if __name__=='__main__':check()

