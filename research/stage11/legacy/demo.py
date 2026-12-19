"""Recreate one complete group without the research-only competitors."""
from runtime import *
from cradle10 import fit
from rotation import worlds as rot
from challenge import worlds as hist
from regression.remix import worlds as mix
from temporal import echo
from frontier import validate
def check(g=0):
    validate()
    for s,rows in [('rotation',rot.make(g)),('history',hist.make(300+g)+[echo.make(300+g)[0]]),('remix',mix.make(300+g))]:
        for d in rows:
            pool,ask,rx,review,seen,done=expose(d,48)
            m=fit(pool,ask,rx,review)
            assert done and len(seen)==48
            p=m(d['x'][208:464]);mae=abs(d['y'][208:464]-p).mean()
            if (P/'private'/f'frontier_{g}.json').exists():
                D=json.loads((P/'private'/f'frontier_{g}.json').read_text())
                ref=next(r for r in D if r['suite']==s and r['law']==d['name'] and r['arm']=='full')
                assert abs(mae-ref['mae'])<1.e-8
            pid,block=m.plan(pool[0],0.,6.,pool[1:17,:6].reshape(16,2,3,3))
            assert 0<=pid<16 and block.shape==(3,3)
            print(s,d['name'],m.evidence['installed'],round(float(mae),5),pid,flush=True)
if __name__=='__main__':check()
