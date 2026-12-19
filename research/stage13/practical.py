"""Post-score budget sensitivity. No changes to the locked comparisons."""
from stress.study import world,check
from study import *
from discover import Lab,ONE,construct,Limit

def trial(g):
    rows=[]
    for k in range(5):
        m=world(g,k)
        seed=130701+g*50+k
        rng=random.Random(seed+300)
        def observe(w):return m.run(w)[1]+rng.gauss(0,.055)
        h,tests,_,paid=learn(observe,seed,confirm=96)
        trained=compile_graph(h,tests)
        def submit(method,p,a,j):
            rows.append(dict(group=g,family=k,method=method,trial=j,calls=len(a),actions=sum(map(len,a)),exact=checks.audit(m,p)['exact']))
        submit('early',trained,paid,0)
        for trial in range(12):
            rng=random.Random(seed+300)
            r=random.Random(13111517+trial)
            panel=ONE+[(a,a) for a in A]
            lab=Lab(observe,768)
            h=construct(lab,ONE);tests=ONE
            try:
                while len(lab)<lab.budget:
                    h=construct(lab,panel)
                    tests=panel[:]
                    while True:
                        suffix=tuple(r.choices(A,k=r.randint(2,8)))
                        if suffix not in panel:break
                    panel.append(suffix)
            except Limit:pass
            submit('fixed_extended',compile_graph(h,tests),lab.log,trial)
    return rows
if __name__=='__main__':
    check()
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows=sum(pool.map(trial,range(16)),[])
    for m in ['early','fixed_extended']:
        for k in range(5):
            v=[t for t in rows if t['method']==m and t['family']==k]
            print(k,m,len(v),sum(r['exact'] for r in v),round(np.mean([r['calls'] for r in v]),1),round(np.mean([r['actions'] for r in v]),1))
    write(R/'practical.csv',rows)

