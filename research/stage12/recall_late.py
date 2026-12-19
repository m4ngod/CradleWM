"""Supplementary descriptive replay of frozen 12-B choices on both later studies.
No refit or selection by score. Summaries use the same four trajectories of ablation.
"""
from order.study import *
from last import study as final
import recall
def trial(mode,g):
    assert mode in ('E','F')
    (check if mode=='E' else final.check)(mode)
    offset=48 if mode=='E' else 64
    d=json.loads((P/'private'/f'{mode}{g:02d}.json').read_text('utf8'))
    devices=(new_devices if mode=='E' else final.new_devices)(g,mode)
    new=[lex.Primitive(t) for t in d['devices'][:12]]
    old=[]
    for i,v in enumerate(devices[:12]):
        x,_,y=data(v[0],g+offset,i,0)
        old.append(lex.legacy(lex.calibrated(x[:48]),y))
    rr=d['rules'][:2]
    choices=[(i,j) for i in range(12) for j in range(2)]
    rows=[]
    for i in range(8,12):
        for j in range(2):
            rng=np.random.default_rng([1205121,g+offset,i,j])
            x=rng.uniform(-1.,1.,(448,8,3))
            noise=rng.normal(0,.35*np.sqrt(2),192)
            sensor=devices[i][j+1]
            order=[choices[k] for k in rng.permutation(24)]
            for arm,bank,rule in [('active',new,'full'),('passive',new,'full'),('removed',new,'full'),
                                ('oldop',old,'full'),('oldall',old,'oldgrammar'),
                                ('scrambled',new,'random'),('oracle',new,'full')]:
                visible=[(a,b) for a,b in order if arm!='removed' or a!=i]
                library=[(model.load(rr[b][rule]),bank[a]) for a,b in visible]
                called=[]
                def observe(k):
                    assert 0<=k<192 and len(called)<8 and k not in called
                    called.append(k)
                    return float(sensor(x[k:k+1])[0]+noise[k])
                if arm=='oracle':
                    k=visible.index((i,j));f=rw.Calibrated(*library[k])
                else:
                    f,k,ids=recall.predict(library,x[:192],observe,arm!='passive')
                    assert len(called)==8 and called==ids
                a,b=visible[k]
                v=f(x[192:]);target=sensor(x[192:])
                rows.append(dict(group=g,device=i-8,context='AB'[j],arm=arm,mae=mae(v,target),
                       identity=int(i==a),apparatus=int(j==b),both=int(i==a and j==b),
                       paid=len(called),selection=a,route=b,queries=' '.join(map(str,called))))
    return rows
if __name__=='__main__':
    mode=sys.argv[1]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows=sum(list(pool.map(trial,[mode]*16,range(16))),[])
    means,tests=recall.summarize(rows)
    for name,table in [('recall',rows),('recall_means',means),('recall_tests',tests)]:write(P/'results'/mode,name,table)
    for v in means[-7:]:print(v['arm'],round(v['mae'],3),v['both'])

