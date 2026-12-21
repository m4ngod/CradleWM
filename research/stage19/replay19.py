"""Independent reconstruction of controller choices on saved, paid observations.
Does not generate a single test action or consult any simulated world.
"""
from score19 import *

def replay(job):
    root,mode,c,g=job
    path=root/mode/(c+str(g));agent=Agent()
    logs=lines(path/'log.jsonl')
    mem=lines(path/'memory.jsonl')
    cnt=0
    with np.load(path/'obs.npz') as obs:
        for k,d in enumerate(logs):
            r,u,y=[obs[str(k)+field] for field in 'ruy']
            bought=[]
            def meter(cmd):
                if cmd is None:
                    assert not bought
                    bought.append(-1)
                    return r.copy()
                j=len(bought)-1
                assert 0<=j<len(u)
                np.testing.assert_array_equal(u[j],cmd)
                bought.append(j)
                return y[j].copy()
            seed=opaque(seeds(c,g,k))
            case,w,menu,added,steps,why=experiment(agent,meter,seed)
            assert len(bought)==len(u)+1
            assert d['decision']==info(w) and d['model']==json.loads(encode(w.m.record()))
            assert d['reason']==why and d['checks']==steps and d['added']==added
            assert d['options']==[info(q) for q in menu]
            assert d['selected']=={key:info(q) for key,q in controls(menu,w).items()}
            assert digest(agent.record())==digest(mem[k])
            agent=Agent.restore(encode(agent.record()))
            cnt+=len(steps)
    return len(logs),cnt

if __name__=='__main__':
    verify()
    work=[j for kind in ('history','new') for j in jobs(P/'evidence'/kind,kind) if j[1]=='active']
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 8) as pool:
        results=list(pool.map(replay,work))
    print('PASS paid-only reconstruction, visits and planning blocks:',np.sum(results,axis=0))

