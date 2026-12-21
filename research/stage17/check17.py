"""Numerical verification of the Stage 17 package, including original memory hashes."""
from score17 import *
import tempfile,shutil
def verify_bundle():
    ids=json.loads((P/'results'/'inputs.json').read_text())
    assert (ids['learner'],ids['worlds'])==verify(True)
    assert ids['forecasts']==sha(P/'evidence'/'forecasts.lock')
    assert ids['scorer']==sha(P/'score17.py')
    expected=json.loads((P/'evidence'/'forecasts.lock').read_text())
    for name,v in expected.items():
        if Path(name).name.startswith('forecasts'):continue
        assert sha(P/'evidence'/name)==v,name
    rows=read(P/'results'/'scores.csv')
    assert len(rows)==576
    for s in rows:
        for key,v in s.items():
            if key in ('policy','stream','source','checksum','panel','action') or v=='':continue
            try:s[key]=int(v)
            except ValueError:s[key]=float(v)
    j=0
    for pol in POLICIES:
        for c in 'abcd':
            for g in range(8):
                f=P/'evidence'/pol/(c+str(g))
                d=jlines(f/'decisions.jsonl')
                banks=observed_memory(jlines(f/'snapshots.jsonl'),d)
                for arm in NEURAL:
                    assert [x['checksum'] for x in jlines(f/(arm+'.jsonl'))]==[x['checksum'] for x in d]
                with np.load(f/'traces.npz') as obs:
                    for k,b in enumerate(banks):
                        x=rows[j];j+=1
                        assert x['policy']==pol and x['stream']==c+str(g) and x['visit']==k
                        assert fingerprint(*[obs[q][k] for q in ('reset','u','y')])==x['checksum']==d[k]['checksum']
                        for mode in MODES:assert len(b[mode])<=K
    with tempfile.TemporaryDirectory(dir=P/'tmp') as temp:
        tables(rows,Path(temp))
        for f in Path(temp).glob('*.csv'):
            a=read(f);b=read(P/'results'/f.name)
            assert len(a)==len(b)
            for x,y in zip(a,b):
                assert x.keys()==y.keys()
                for k in x:
                    if x[k]!=y[k]:assert abs(float(x[k])-float(y[k]))<1e-10,(k,x[k],y[k])
    print('PASS | 576 visits, 3456 bank digests, observation checksums, statistics')
    return expected
if __name__=='__main__':
    expected=verify_bundle()
    if len(sys.argv)>1:
        mode=sys.argv[1]; where=Path(sys.argv[2]).resolve()
        if mode=='attach':
            assert not list(where.glob('*/*/done'))
            for name,v in expected.items():
                f=where/name
                if f.name.startswith(('vcd.','jepa.','comet.')) or f.name=='done':continue
                assert sha(f)==v,name
            for name in expected:
                f=where/name
                if f.name.startswith(('vcd.','jepa.','comet.')) or f.name=='done':
                    if f.exists():raise FileExistsError(name)
                    shutil.copyfile(P/'evidence'/name,f)
        else:assert mode=='compare'
        assert ready(where)==sha(P/'evidence'/'forecasts.lock')
        print('PASS | complete manifest',len(expected))

