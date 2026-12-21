"""Descriptive mechanisms only. No decisions in the primary tests depend on this script."""
from score24 import *
def oracle(u,f):
    _,a=f(u)
    b=np.pad(a,((0,0),(1,0)))[:,:-1]
    # Replace latent state with an exact simulator trajectory, including its
    # previous value up to an unknown affine offset at initialization.
    return g.design(np.stack([b,a],axis=-1)[None],u,True)[0]
def audit_one(job):
    root,c,j,l=job; op=c+str(j)+'_'+str(l)
    info=json.loads((root/(op+'.json')).read_text('utf8'))
    seed=info['seed']
    f=env(c,j)[0]
    u=test(seed,0,8)
    y=f(u)[0][:,-1]
    with np.load(root/(op+'.npz')) as db:
        tr,obs=db['inputs0'],db['readings0']
        B=g.linear(oracle(tr,f),obs.reshape(-1,5),.012)
        pred=(oracle(u,f)@B).reshape(len(u),8,5)[:,-1]
        before=float(abs(db['0_before_8']-y).mean())
        after=float(abs(db['0_active_8']-y).mean())
        record=dict(family=c,setting=c+str(j),acq=l,prior=before,chosen=after,L=line(y),privileged=float(abs(pred-y).mean()),
                   trigger=int(info['S']['challenger'] is not None),written=int(info['S']['policy']['active']['write']))
        s=info['S']['challenger']
        if s is None:return record
        m=g.fit(s,tr,obs)
        a,b=(m.states(x)[0] for x in (calibrate(seed),u))
        record.update(trace(f,seed,dict(state_cal=a[:,:,-1],state_held=b[:,:,-1],max_cal=np.max(abs(a)),max_held=np.max(abs(b)))))
        record['latent']=int(min(record['r2'],record['within'])>=.8 and record['peak']<50)
        record['graph']=float(abs(db['0_blind_8']-y).mean())
        record['shape']=str(s['nodes'])
        record['rich']=int(s['rich'])
        # Shuffle carried values across paths before the final step.
        w,k=np.array([s['w']]),np.array([s['nodes']])
        wp=b[:,-1,0]
        v=[np.ones_like(wp),*u[:,-1].T,np.roll(wp,1)]
        offset=0
        for q in k[0]:
            end=offset+len(v)
            out,_=g.activation(np.stack(v,axis=-1)@w[0,offset:end],q)
            v.append(out);offset=end
        x=g.design(np.stack(v[3:],axis=-1)[None,:,None,:],u[:,-1:],s['rich'])[0]
        pred=np.clip(x@m.coef,-m.bound,m.bound)
        record['shuffled']=float(abs(pred-y).mean())
        return record
if __name__=='__main__':
    root=P/sys.argv[1];dest=P/sys.argv[2];audit(root)
    rows=[audit_one(job) for job in jobs(root)]
    write(dest/'diagnosis.csv',rows)
    for c in ['a','b','c','ab','abc']:
        a=[r for r in rows if r['family'] in c]
        print(c,len(a),{k:round(avg(a,k),5) for k in 'prior chosen L privileged trigger written r2 within latent graph shuffled'.split() if avg(a,k)!=''})
        print('Privileged passes',sum(r['privileged']<=r['L'] for r in a),'out of',len(a))
