from study import *
from discover import Lab,ONE,construct,Limit
import math
D=P/'stress'
def inputs():
    verify()
    return hashes([D/x for x in ('PLAN.md','study.py','__init__.py')]+[P/'exam.json',P/'seal.json'])
def check():
    assert json.loads((D/'seal.json').read_text())==inputs()
    assert json.loads((D/'extra.json').read_text())==hashes([D/'seal.json']+subtree('stress/extra'))
def world(g,k):
    if k<3:return instrument(g,k)
    from stress.extra import make
    go,out=make(g,k-3)
    assert len(go)==len(out) and 1<=len(go)<=16
    assert all(len(r)==5 and all(0<=v<len(go) for v in r) for r in go)
    assert all(len(r)==5 and all(-2<=v<=2 for v in r) for r in out)
    return Machine([list(map(int,r)) for r in go],[list(map(int,r)) for r in out],[])
class Meter:
    def __init__(self,m,g,k,sd,mode):
        self.m=m;self.base=bytes([g,k]);self.sd=sd;self.mode=mode;self.count=0
    def __call__(self,w):
        rng=random.Random(self.base+bytes(w))
        hidden=self.m.run(w)[1]
        total=0
        for j in range(1,10):
            if self.count>=768:raise Limit
            self.count+=1
            total+=hidden+rng.gauss(0,self.sd)
            if self.mode=='single' or (self.mode=='three' and j==3):break
            if self.mode=='select':
                logs=[-j*.5*((a-total/j)/self.sd)**2 for a in range(-2,3)]
                if 1/sum(math.exp(t-max(logs)) for t in logs)>.9998:break
        return total/j
def trial(g):
    check();rows=[];programs=[]
    for k in range(5):
        m=world(g,k)
        seed=130701+g*50+k
        rng=random.Random(seed+641500)
        words=[tuple(rng.choices(A,k=n)) for n in (48,96) for _ in range(128)]
        target=m.predict(words)
        def submit(h,t,cost,mode,sd):
            p=compile_graph(h,t)
            result=checks.audit(m,p)
            rows.append(dict(group=g,family=k,sd=sd,method=mode,paid=cost,
                states=len(h.go),vars=len(p.start),exact=result['exact'],error=checks.error(p.predict(words),target)))
            if k>=3 and sd==.055:programs.append(dict(group=g,family=k,method=mode,program=p.export()))
        for method in ('adaptive','fixed10','rich'):
            r=random.Random(seed+300)
            def see(w):return m.run(w)[1]+r.gauss(0,.055)
            if method=='fixed10':
                a=Lab(see,768)
                tests=ONE+[(i,i) for i in A]
                base=construct(a,ONE)
                try:h=construct(a,tests)
                except Limit:h,tests=base,ONE
                submit(h,tests,len(a),method,.055)
            else:
                h,t,_,a=learn(see,seed,variant='two' if method=='rich' else 'adaptive',budget=4096 if method=='rich' else 768)
                submit(h,t,len(a),method,.055)
        if k>=3:continue
        for sd in (.20,.32):
            for method in ('single','three','select'):
                meter=Meter(m,g,k,sd,method)
                h,t,_,a=learn(meter,seed)
                submit(h,t,meter.count,method,sd)
    return rows,programs
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(max_workers=12) as pool:
        batches=list(pool.map(trial,range(16)))
    a=[s for u,v in batches for s in u]
    write(R/'stress.csv',a)
    (R/'extra_programs.json').write_text(json.dumps([s for u,v in batches for s in v]),encoding='utf8')
    for sd,m,k in sorted(set((r['sd'],r['method'],r['family'] if r['sd']==.055 else -1) for r in a)):
        ix=[r for r in a if r['method']==m and r['sd']==sd and (k==-1 or r['family']==k)]
        print(sd,m,k,sum(q['exact'] for q in ix),len(ix),np.mean([q['error'] for q in ix]),np.mean([q['paid'] for q in ix]))

