"""Compare regenerated and archived scores. Run python -B compare24.py rescored."""
from pathlib import Path
import sys,csv,math
p=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf8',newline='') as r:return list(csv.DictReader(r))
def equal(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=1.e-8,abs_tol=1.e-9)
    except ValueError:return False
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    dest=p/sys.argv[1]
    assert dest.resolve()!=(p/'results').resolve()
    for f in [p/'results'/n for n in ('primary.csv', 'summary.csv')]:
        a=read(f);b=read(dest/f.name)
        assert len(a)==len(b)
        for i,(r,s) in enumerate(zip(a,b)):
            assert r.keys()==s.keys()
            for k in r:
                if not k.endswith('_time'):assert equal(r[k],s[k]),(f.name,i,k,r[k],s[k])
        print('Matched',len(a),'rows in',f.name)
