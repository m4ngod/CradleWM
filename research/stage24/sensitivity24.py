"""Post hoc Monte Carlo stability check. Regenerate identical fits, new test actions only."""
from score24 import *
def rescore(job):
    import run24 as runner
    folder,c,j,l=job
    path=folder/(c+str(j)+'_'+str(l))
    d=json.loads(path.with_suffix('.json').read_text('utf8'))
    seed=d['seed'];y0=None;rows=[]
    with np.load(path.with_suffix('.npz')) as db:
        for k,(role,f) in enumerate(zip(ROLES,panel(c,j))):
            u,y=db[f'inputs{k}'],db[f'readings{k}']
            if not k:
                entries,records,info,us,ys=measure(seed,paid(f,seed,k),f)
                np.testing.assert_array_equal(us,u);np.testing.assert_array_equal(ys,y)
                assert records==d['records']
            else:
                entries,info=future(seed,k,u,y,records)
                assert info['choices']==d[role]['choices']
            control(entries,u,y)
            oldx=test(seed,k,8)
            x=rng(seed,9700+k).uniform(-1,1,(4096,8,2))
            truth=f(x)[0][:,-1]
            s=dict(setting=c+str(j),acq=l,role=role,L=line(truth))
            for n,m in entries.items():
                np.testing.assert_allclose(db[f'{k}_{n}_8'],m.rollout(oldx)[:,-1],rtol=1e-10,atol=1e-10)
                s[n]=float(abs(m.rollout(x)[:,-1]-truth).mean())
            a=s['active']
            gate=d['S']['policy']['active']['write']
            if k==0:
                # Append new paths, then check the entire original prediction stack.
                store={}
                original=runner.test
                runner.test=lambda seed,k,h:np.vstack((oldx,x))
                try:runner.shadow(u,y,seed,store)
                finally:runner.test=original
                np.testing.assert_allclose(db['external'],store['external'][:,:512],atol=1.e-9,rtol=1.e-9)
                np.testing.assert_allclose(db['manual'],store['manual'][:512],atol=1.e-9,rtol=1.e-9)
                s['ex_min']=min(float(abs(store['external'][:,512:]-truth).mean((1,2)).min()),
                               float(abs(store['manual'][512:]-truth).mean()))
                s['prior']=min(s['opt'+str(i)] for i in range(6))
                s['correct']=int(gate and wins(a,s['before']))
                s['discover']=int(gate and s['prior']>s['L']>=a and wins(a,s['prior'],s['clear'],s['refit']))
                s['external']=int(s['discover'] and s['ex_min']>s['L'] and wins(a,s['ex_min']))
                if gate:
                    z=db['state_cal'].reshape(-1)
                    h=f(calibrate(seed))[1].reshape(-1)
                    w,b=np.linalg.lstsq(np.column_stack([z,z*0+1]),h,rcond=None)[0]
                    states=entries['active'].states(x)[0]
                    p=w*states[:,:,-1]+b;t=f(x)[1]
                    for tag in ['r2','within']:
                        s[tag]=float(1-((p-t)**2).mean()/max(np.var(t),1e-15))
                        p=p-p.mean(0);t=t-t.mean(0)
                    s['recover']=int(min(s['r2'],s['within'])>=.8 and max(abs(states).max(),db['max_cal'])<50)
                else:s['recover']=0
                s['verified']=s['recover']*s['external']
            else:
                take=info['choices']['active']['taken'] and gate
                s['loop']=int(take and rows[0]['correct'] and wins(a,s['cold'],s['before']))
                s['strict']=int(take and wins(a,s['cold'],s['before'],s['forced'],s['clear'],s['refit']))
                s['full']=s['strict']*rows[0]['verified']
            rows.append(s)
    return rows
if __name__=='__main__':
    root=P/sys.argv[1];dest=P/sys.argv[2]
    audit(root)
    with ProcessPoolExecutor(int(sys.argv[3])) as ex:
        rows=[s for blk in ex.map(rescore,jobs(root)) for s in blk]
    write(dest/'sensitivity.csv',rows)
    for c in ('a','b','c','abc'):
        for k in ROLES:
            sub=[s for s in rows if s['setting'][0] in c and s['role']==k]
            print(c,k,round(avg(sub,'active'),6),round(avg(sub,'before'),6),{n:sum(t[n] for t in sub) for n in ('loop','strict','full','discover','external','recover','verified') if n in sub[0]})
    for s in rows:
        if s.get('verified') or (s['role']=='S' and (s['setting'],s['acq']) in [('c5',0),('c7',1)]):
            print(s['setting'],s['acq'],s['L'],s['ex_min'],s['verified'])
