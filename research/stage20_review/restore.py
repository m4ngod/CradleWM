"""Rebuild synthetic Stage 20 observations in a clean archive extraction."""
from attribution import *
if __name__=='__main__':
    check()
    e=ROOT/'evidence'
    refs=json.loads((e/'forecasts.lock').read_text('utf8'))
    for cond,rep in [('three',0),('replica',1)]:
        for c in 'efgh':
            for g in range(8):
                sid=c+str(g)
                folder=e/cond/sid
                folder.mkdir(exist_ok=True,parents=True)
                obs={}
                for k,(_,dev) in enumerate(curriculum(c,g)):
                    vals=measure(dev,[200538,ord(c),g,k,rep],12 if k<4 else 3)
                    for n,v in zip('ruy',vals):obs[str(k)+n]=v
                path=folder/'obs.npz'
                if not path.exists():np.savez(path,**obs)
                with np.load(path,allow_pickle=False) as z:
                    for k,v in obs.items():np.testing.assert_allclose(v,z[k],atol=1e-10,rtol=0)
                if sha(path)!=refs[cond+'/'+sid+'/obs.npz']:print('numeric check passed, bytes changed:',sid,cond)
                if cond=='three':assert sha(folder/'log.jsonl')==refs[cond+'/'+sid+'/log.jsonl']
    print('64 original acquisitions checked')
