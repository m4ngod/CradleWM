"""Exercise the public API separately from the experiment runners."""
from study import *
import cradle13 as c
from stress.study import world,check
from analysis13 import read
from physical.adaptive import predict
import exam
def test():
    verify();check()
    # The program can learn from a reset callback alone. It need not see test machinery.
    m=world(0,1)
    p,info=c.induce(lambda word:m.run(word)[1],seed=130702)
    assert info['calls']==768 and len(p.start)==2 and checks.audit(m,p)['exact']
    assert p.run([0,2,3])[1]==1 and p.run([1,2,3])[1]==-1
    library=c.Library()
    def observe(w):return m.run(w)[1]
    p,a=library.encounter(observe,3)
    saved=library.save()
    q,b=c.Library.restore(saved).encounter(observe,4)
    assert q.address()==p.address() and not a['reused'] and b['reused'] and b['paid']==40
    bundle=json.loads(saved)
    bundle['programs'][p.address()]['start'][0]+=1
    try:c.Library.restore(json.dumps(bundle))
    except ValueError:pass
    else:raise RuntimeError('corruption missed')
    dials=np.random.default_rng(13).uniform(-1,1,(8,64,2))
    X=c.displacement(lambda a,b:2*a+2*b,dials)
    assert X.shape==(8,64)
    catalog=json.loads((P/'physical/follow_catalog.json').read_text())
    for record in catalog:
        r=record['record']
        d=r['pool'][r['selected']]
        obj=c.Motion(d)
        serial=[]
        for x in X:
            obj.reset()
            for i in x:y=obj.step(i)
            serial.append(y)
        assert np.max(np.abs(predict(d,X)-serial))<1e-9
    assert len(catalog)==96
    from physical.follow import batch
    model,record=c.fit_motion(*batch('spring',0))
    data=next(o['record'] for o in catalog if o['family']=='spring' and o['group']==0)
    np.testing.assert_allclose(model.predict(X),predict(data['pool'][data['selected']],X),rtol=1e-7)
    print('Verified API, cache hit, integrity rejection, and 96 continuous streaming models.')
    stats=read('stress')
    refs={(int(t['group']),int(t['family']),t['method']):t for t in stats if t['sd']=='0.055'}
    extra=json.loads((R/'extra_programs.json').read_text())
    for obj in extra:
        g,k=obj['group'],obj['family']
        m=world(g,k);p=Program(**obj['program'])
        assert checks.audit(m,p)['exact']==int(refs[g,k,obj['method']]['exact'])
        rng=random.Random(130701+g*50+k+641500)
        w=[tuple(rng.choices(A,k=n)) for n in (48,96) for _ in range(128)]
        assert checks.error(p.predict(w),m.predict(w))==float(refs[g,k,obj['method']]['error'])
    print('Verified all',len(extra),'additional digital programs.')
    if (P/'MANIFEST.json').exists():
        seal=json.loads((P/'MANIFEST.json').read_text())
        assert all(hashes([P/n])[n]==sha for n,sha in seal.items())
        print('Verified',len(seal),'file hashes.')
if __name__=='__main__':test()
