"""Check against the sealed A and B object-level prediction digests."""
from run import *
from follow.fresh import make
import cradle11
def test():
    rows=list(csv.DictReader(open(P/'results/b_objects.csv')))
    # positive and declined transfers, plus a no-change control
    count=0
    for g,j in [(39,4),(47,3),(22,2),(16,6)]:
        name,kind,src,dst=make(g)[j];edit=None
        for role,fn in [('source',src),('target',dst)]:
            rng=np.random.default_rng([11734016,g,j,int(role=='target')])
            X=rng.uniform(-1.,1.,(464,8,3));eps=rng.normal(0,.35*np.sqrt(2),208)
            y=fn(X[:48])+eps[:48];ry=fn(X[192:208])+eps[192:]
            for arm in ['auto','screened','open' if role=='source' else 'induced']:
                review=cradle11.prepare(X[:48],y,X[192:208],mode=arm,edit=edit if arm=='induced' else None)
                m=review(ry)
                try:review(ry)
                except RuntimeError:pass
                else:raise AssertionError('double review')
                k='cwm' if arm=='screened' else arm
                ref=next(v for v in rows if v['role']==role and v['family']==name and int(v['group'])==g and v['arm']==k)
                assert hasharray(m.predict(X[208:]))==ref['hash'],(g,j,role,arm)
                if arm=='open':edit=json.loads(dump(m.edit))
                count+=1
    print(count,'controller outputs exactly match frozen run')
if __name__=='__main__':test()
