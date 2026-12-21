"""Development-only comparison on the same paid A, B and hybrid traces as Stage 19."""
from score20 import *
from learner20 import *
def history_job(row):
    sid=row['stream'];c=sid[0];g=int(sid[1]);k=int(row['visit'])
    dev=importlib.import_module('past.panel_'+c).make(g)[9]
    a=CradleWM()
    with np.load(P/'history'/'paid.npz') as bank:
        for i in (0,1,k):
            r,u,y=[bank[sid+'_'+str(i)+v] for v in 'ruy']
            selected=a.learn(r,u,y)
    assert len(u)==int(row['original_traces'])
    arms={v.name:v for v in a.pairs if v.src==(0,1)}
    arms.update({v.name:v for v in a.single if v.src==(0,)})
    oldA,oldB=[m.carrier for m in a.previous]
    fixed=wire(oldA,oldA,batch(u,y,oldA.sensor,2))
    arms['own_wire']=fixed
    arms['chosen20']=selected
    arms['no_pair']=a.ctrl['single']
    arms['fresh']=a.ctrl['cold']
    result=dict(stream=sid,n=len(u),method=selected.name,order=','.join(map(str,selected.src)))
    for h in (8,32):
        t=sd([192380,ord(c),g,k,1907113,h]).uniform(-1,1,(4096,h,2))
        gold=dev(t)
        for name,v in arms.items():
            result[name+str(h)]=mean(mae(v.rollout(t[i:i+256])[:,-1],gold[i:i+256])
                              for i in range(0,len(t),256))
        result['deployed19'+str(h)]=float(row['chosen'+str(h)])
        assert abs(result['raw'+str(h)]-float(row['swap'+str(h)]))<1.e-9
        assert abs(result['fresh'+str(h)]-float(row['cold'+str(h)]))<1.e-9
    return result
if __name__=='__main__':
    work=[r for r in read(P/'history'/'diagnostic19.csv') if r['role']=='cross']
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(history_job,work))
    print('32 paid Stage 19 cross cases')
    print({k:round(mean(r[k] for r in rows),5) for k in rows[0] if k.endswith('8')})
    target=P/'results'/'history.csv'
    if target.exists():
        from check20 import compare
        # The legacy learner only proposes some alternatives on certain encounters.
        saved=read(target)
        assert set(saved[0])==set().union(*(r.keys() for r in rows))
        compare(saved,[{k:r.get(k,'') for k in saved[0]} for r in rows])
        print('PASS historical replay')
    else:write(target,rows)

