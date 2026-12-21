"""Conditional replay. Run from any directory with python -B figures/replay.py."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,hashlib,json,csv
from concurrent.futures import ProcessPoolExecutor
from mechanism import E,P,table,replay,env,paid,g,np
from pathlib import Path
H=Path(__file__).resolve().parent
policies=('active','random','cover')
def one(path):
    d=json.loads(path.read_text(encoding='utf8'))
    seed=d['seed']
    c,i,l=chr(seed[0]),seed[1],seed[2]
    setting=c+str(i)
    R=next(v for v in table('scores') if v['setting']==setting and v['role']=='R' and int(v['acq'])==l)
    prior,new=float(R['before8']),float(R['blind8'])
    orig=replay(path)
    for k in policies:
        assert float(R[k+'8'])==(new if orig[k]['write'] else prior)
        assert d['records'][k]==d['records']['blind' if orig[k]['write'] else 'before']
    f=env(c,i)[0]
    u,y=paid(f,seed,0)
    p,q=[g.fit(d['S'][k],u,y) for k in ('prior_spec','challenger')]
    vals=[]
    for b in range(128):
        rng=np.random.default_rng([241219,*seed,b])
        pool=rng.uniform(-1,1,(64,2,8,2))
        pool[:,1,-3:]=pool[:,0,-3:]
        noise=rng.normal(0,.06,(2,8,5))
        choice=g.select(p,q,pool,u)
        r=[]
        for k in policies:
            x=pool[choice[k]]
            clean=f(x)[0]
            w=g.validate(p,q,x,clean+noise)['write']
            r.append([np.linalg.norm(clean[0,-3:]-clean[1,-3:]),new if w else prior,float(w)])
        vals.append(r)
    a=np.mean(vals,axis=0)
    out=dict(setting=setting,acq=l,before=prior,unconditional=new)
    for j,k in enumerate(policies):
        for t,col in enumerate(['signal','R','rate']):out[col+'_'+k]=float(a[j,t])
    return out

def report(data):
    assert [r['setting']+'_'+str(r['acq']) for r in data]==[c+str(i)+'_'+str(l) for c in 'abc' for i in range(8) for l in range(3)]
    draw=np.random.default_rng(241220).integers(0,8,(30000,3,8))+np.arange(3)[None,:,None]*8
    for topic in ('signal','R','rate'):
        a=np.array([[float(r[topic+'_'+k]) for k in policies] for r in data]).reshape(24,3,3).mean(1)
        print(topic,'mean',a.mean(0),'families',a.reshape(3,8,3).mean(1))
        if topic=='rate':continue
        for i in (1,2):
            d=a[:,0]-a[:,i]
            lo,hi=np.quantile(d[draw].mean((1,2)),[.025/4,1-.025/4])
            print(topic,policies[i],d.mean(),lo,hi,'directions',sum(d>1e-10),sum(d< -1e-10))
    print('Old and unconditional R',np.mean([[float(r['before']),float(r['unconditional'])] for r in data],0))
if __name__=='__main__':
    assert __debug__
    files=sorted((E/'forecasts').glob('*.json'))
    assert len(files)==72
    target=H/'replay.csv'
    if '--summary' in sys.argv:
        with target.open(encoding='utf8') as f:data=list(csv.DictReader(f))
    else:
        print('Plan digest',hashlib.sha256((H/'REPLAY.md').read_bytes()).hexdigest(),flush=True)
        with ProcessPoolExecutor(6) as ex:data=list(ex.map(one,files))
        if target.is_file():
            with target.open(encoding='utf8') as f:ref=list(csv.DictReader(f))
            assert len(data)==len(ref)
            for row,old in zip(data,ref):
                assert row['setting']==old['setting']
                for k in row:
                    if k!='setting':assert np.isclose(row[k],float(old[k]),atol=1e-10,rtol=1e-10)
            print('Reproduced all 72 rows')
        else:
            with target.open('x',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
    report(data)
