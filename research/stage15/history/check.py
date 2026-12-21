"""Check the frozen protocol and outputs, then replay the thermal example directly."""
import json
from hashlib import sha256
from pathlib import Path
from audit import P, seal, rows, paired_key, margin, aggregate, np, RESULTS
from fragments import Formula, dictionary
from lock14 import evidence


def check():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    seal(False)
    evidence()
    evidence(exam=True)
    before = json.loads((P/'initial/audit.lock').read_text('utf8'))
    after = json.loads((P/'audit.lock').read_text('utf8'))
    assert {k for k in before if before[k]!=after[k]}=={'audit.py'}
    previous=(P/'initial/audit.py.txt').read_bytes()
    assert sha256(previous).hexdigest()==before['audit.py']
    assert previous.replace(b"    return int(row['group']),int(row['mechanism'])",
        b"    # The historical rebind.csv has family but no mechanism index.\n    return int(row['group']),row['family']") == (P/'audit.py').read_bytes()
    details=rows(P/'scores.csv')
    logs=json.loads((P/'proposals.json').read_text('utf8'))
    assert len(details)==len(logs)==25 and len(rows(P/'donors.csv'))==156
    deep=[r for r in details if int(r['depth'])>=2]
    assert len(deep)==13
    for r,d in zip(details,logs):
        assert (int(r['group']),int(r['mechanism']))==(d['group'],d['mechanism'])
        source=Formula.restore(dict(keys=d['source'],gain=[],bias=0)).keys
        for k in ('parts','blind'):
            fitted=Formula.restore(d['routes'][k]['program'])
            bank=set(dictionary(source,blind=k=='blind'))
            assert len(bank)==int(r[k+'_terms'])
            assert set(fitted.keys)<=bank
        actual=float(r['parts_deployed'])
        best=min(float(r[k]) for k in ['cold','whole_deployed','permuted_deployed','blind_deployed'])
        assert int(r['strict'])==int(r['parts_deep_used'])*margin(actual,best)
    assert sum(int(r['parts_deep_used']) for r in deep)==3
    assert sum(int(r['strict']) for r in deep)==2
    assert sum(int(r['strict']) for r in details)==2
    source_gain=sum(float(r['cold'])-float(r['parts_deployed']) for r in details)
    all64=[r for r in rows(RESULTS/'scores.csv') if r['role']=='target' and r['policy']=='active']
    assert len(all64)==64
    ref={paired_key(r):float(r['cold']) for r in all64}
    for r in details:
        np.testing.assert_allclose(float(r['cold']),ref[paired_key(r)],rtol=1.e-10)
    summary={r['sample']:r for r in rows(P/'summary.csv') if r['method']=='parts'}
    for label,group in [('deep13',deep),('eligible25',details),('all64',all64)]:
        expected=np.mean([ref[paired_key(r)] for r in group])-source_gain/len(group)
        np.testing.assert_allclose(float(summary[label]['deployed']),expected,atol=1.e-10)

    # Independent implementation of the first thermal item's four readout features.
    item=next(i for i,r in enumerate(details) if paired_key(r)==(0,"Thermal"))
    program=Formula.restore(logs[item]['routes']['parts']['program'])
    assert program.keys==tuple([('end',('slow',('square',('x',j)))) for j in (1,2,0)]
                                +[('end',('square',('x',1)))])
    from exam14 import make
    x=np.random.default_rng([14261220,0,1,1]).uniform(-1.,1.,(464,8,3))[208:]
    val=(x**2 * (.65**np.arange(7,-1,-1))[None,:,None]).sum(1)
    pred=program.bias+val[:,[1,2,0]] @ program.gain[:3]+program.gain[3]*x[:,-1,1]**2
    np.testing.assert_allclose(pred,program(x),atol=1.e-10)
    err=float(np.mean(abs(pred-make(0)[1][2](x))))
    np.testing.assert_allclose(err,float(details[item]['parts_deployed']),atol=1.e-10)
    print('Checked denominators, policy and all fragment origins. Thermal group 0 MAE',err)
    print('Share of total gain', (float(details[item]['cold'])-err)/source_gain)


if __name__=='__main__':
    check()
