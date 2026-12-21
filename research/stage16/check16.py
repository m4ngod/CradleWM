"""Offline audit for the packaged data. Requires NumPy. No network or torch needed."""
from score16 import *
from tempfile import TemporaryDirectory
import shutil

def verify_payload():
    report=P/'results'
    ids=json.loads((report/'inputs.json').read_text())
    assert (ids['learner'],ids['worlds'])==verify(True)
    assert ids['scorer']==sha(P/'score16.py')
    assert ids['forecasts']==sha(P/'evidence'/'forecasts.lock')
    expect=json.loads((P/'evidence'/'forecasts.lock').read_text())
    data=read(report/'scores.csv')
    assert len(data)==576
    strings='policy panel stream action family parents checksum'.split()
    for s in data:
        for k,v in s.items():
            if k in strings or v=='':continue
            s[k]=float(v) if k.endswith(('8','32')) or k=='scale' else int(v)
    for name,value in expect.items():
        f=P/'evidence'/name
        if not f.name.startswith('forecasts'):
            assert sha(f)==value,name
    for policy in POLICIES:
        for c in 'abcd':
            for g in range(8):
                sid=c+str(g)
                folder=P/'evidence'/policy/sid
                subset=[r for r in data if r['policy']==policy and r['stream']==sid]
                logs=jsonl(folder/'decisions.jsonl')
                memory=jsonl(folder/'snapshots.jsonl')
                assert len(logs)==len(memory)==len(subset)==9
                with np.load(folder/'traces.npz') as z:
                    for k,r in enumerate(subset):
                        assert r['visit']==k and r['phase']==PHASE[k]
                        assert r['checksum']==logs[k]['checksum']==fingerprint(*[z[n][k] for n in ['reset','u','y']])
                        assert digest(memory[k])==logs[k]['main']['post']
                        assert logs[k]['main']['pre']==(digest(memory[k-1]) if k else digest(Agent().snapshot()))
                for a in NEURAL:
                    assert [t['checksum'] for t in jsonl(folder/(a+'.jsonl'))]==[t['checksum'] for t in subset]
    with TemporaryDirectory(dir=P/'tmp') as folder:
        out=Path(folder)
        reports(data,out)
        for table in ('means','primary','audit','challenge'):
            a,b=[read(d/(table+'.csv')) for d in (report,out)]
            assert len(a)==len(b)
            for u,v in zip(a,b):
                assert set(u)==set(v)
                for k in u:
                    if u[k]!=v[k]:assert abs(float(u[k])-float(v[k]))<1e-10
    print('PASS | locks, 576 observation digests and memory transitions, 4 aggregate tables')
    return expect

if __name__=='__main__':
    expected=verify_payload()
    if len(sys.argv)==3:
        target=Path(sys.argv[2]).resolve()
        if sys.argv[1]=='attach':
            # First run run16.py generate on target under the recorded environment.
            assert all(not (target/p).exists() for p in expected if p.endswith('done'))
            for name,checksum in expected.items():
                f=target/name
                if f.name.startswith(('jepa.','vcd.','comet.')) or f.name=='done':continue
                assert sha(f)==checksum,name
            for name in expected:
                f=target/name
                if f.name.startswith(('jepa.','vcd.','comet.')) or f.name=='done':
                    shutil.copyfile(P/'evidence'/name,f)
        else:assert sys.argv[1]=='compare'
        assert ready(target)==sha(P/'evidence'/'forecasts.lock')
        print('PASS | full forecast identity',len(expected))

