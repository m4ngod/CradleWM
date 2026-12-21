from base20 import *
from align20 import *
import importlib
def run(key):
    c,g=key
    devs=importlib.import_module('past.panel_'+c).make(g)
    data=[measure(devs[i],[2018,ord(c),g,i],12) for i in (0,1,9)]
    def source(k):
        r,u,y=data[k]
        car=train(batch(u,y,np.stack([r.mean(0),np.ones(5)]),2),2,.18,9,np.stack([r.mean(0),np.ones(5)]))
        return extract(k,u,y,r,car)
    a,b=[source(i) for i in range(2)]
    r,u,y=data[-1]
    tests=sd([203132,ord(c),g]).uniform(-1,1,(256,8,2))
    truth=devs[9](tests)
    out=[]
    for n in [3,6,12]:
        zero=r.mean(0)
        z=(y[:n]-zero).reshape(-1,5)
        x=lag(phi(u[:n]),8).reshape(-1,8,9)
        case=old.Case(r,u[:n],y[:n])
        q=old.select(case.new+case.novel).m
        raw=replace(a.carrier,drive=b.carrier.drive,link=b.carrier.link)
        opts=[q,raw]
        for f in [b.f,a.f,np.eye(9)[:,:2],np.eye(9)]:
            opts.append(fit(x,f,a.h,z,zero))
        opts+=[fit(x,b.f,b.h,z,zero),wire(a.carrier,b.carrier,batch(u[:n],y[:n],a.carrier.sensor,2))]
        out.append([mae(m.rollout(tests)[:,-1],truth) for m in opts])
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(8) as p:
        v=np.array(list(p.map(run,[(c,g) for c in 'abcd' for g in range(8)])))
    print('n=3 6 12; cold raw aligned same linear wide revPlant wire')
    for i in range(4):
        print('abcd'[i],v[i*8:i*8+8].mean(0).round(4))
    print('all',v.mean(0).round(4))

