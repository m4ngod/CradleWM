"""Prospective storage experiment. Selection does not receive instrument IDs, true tables or test labels."""
import math,random
from discover import A,label,learn,compile_graph,Machine

def words(n,r,lo,hi):
    return [tuple(r.choices(A,k=r.randint(lo,hi))) for _ in range(n)]

class Store:
    def __init__(self,method,capacity=3):
        self.method=method
        self.capacity=capacity
        self.records={}
        self.active={}
    def utility(self,k,t):
        last,n,credit,cost=self.records[k]
        if self.method=='recent':return (last,n)
        if self.method=='frequency':return (n,last)
        return (credit*.94**(t-last)*cost,last)
    def select(self,probes,outcomes,t):
        for k in sorted(self.active,key=lambda k:self.utility(k,t),reverse=True):
            p=self.active[k]
            if all(p.run(w)[1]==v for w,v in zip(probes,outcomes)):return k
        return None
    def record(self,p,cost,t):
        if self.method=='empty':return
        k=p.address()
        last,n,credit,price=self.records.get(k,(t,0,0,cost))
        self.records[k]=t,n+1,1+credit*.94**(t-last),price
        self.active[k]=p
        if len(self.active)>self.capacity:
            del self.active[min(self.active,key=lambda j:self.utility(j,t))]
        assert len(self.active)<=self.capacity

def rewire(w,r):
    ix=list(A);r.shuffle(ix)
    return Machine([[row[i] for i in ix] for row in w.go],[[row[i] for i in ix] for row in w.out],[])
def evaluate(group,models):
    r=random.Random(730021+group)
    worlds=[rewire(m,r) for _ in range(3) for m in models]
    cold=[]
    for j,m in enumerate(worlds):
        noise=random.Random(131002+group*71+j)
        graph,tests,hist,log=learn(lambda w:m.run(w)[1]+noise.gauss(0,.055),19090,confirm=96)
        cold.append((compile_graph(graph,tests),len(log),sum(map(len,log))))
    result=[]
    for scheme in ('change','uniform'):
        r=random.Random(741083+group+1000*(scheme=='change'))
        order=list(range(9));r.shuffle(order)
        policies={k:Store(k) for k in ('value','recent','frequency','empty')}
        for t in range(120):
            hi=order[(t//40)*3:(1+t//40)*3]
            low=[i for i in order if i not in hi]
            device=r.choice(range(9)) if scheme=='uniform' else r.choice(hi if r.random()<.8 else low)
            env=worlds[device]
            probe=words(40,r,1,19)
            measured=[label(env.run(w)[1]+r.gauss(0,.055)) for w in probe]
            choices={}
            for name,s in policies.items():
                match=s.select(probe,measured,t)
                if match is not None:
                    p=s.active[match];price=0;actions=0
                else:
                    p,price,actions=cold[device]
                s.record(p,price,t)
                choices[name]=(p,match is not None,40+price,sum(map(len,probe))+actions,len(s.active))
            # No future outcomes affect the next choice, not even for validation.
            check=words(96,r,48,64)
            y=env.predict(check);measured_error={}
            for name,(p,hit,paid,steps,size) in choices.items():
                k=p.address()
                if k not in measured_error:
                    measured_error[k]=sum(a!=b for a,b in zip(p.predict(check),y))/len(y)
                result.append(dict(group=group,scheme=scheme,round=t,method=name,device=device,program=k,
                                   hit=int(hit),calls=paid,actions=steps,size=size,error=measured_error[k]))
    return result

