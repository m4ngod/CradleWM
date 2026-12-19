"""Leave routing to the learner. Only the evaluator knows the true candidate index."""
from run import *

def choose(predictions,observe,adaptive=True):
    n,m=predictions.shape
    assert m==192 and n>=2
    logp=np.zeros(n)
    ids=[]
    for r in range(8):
        if adaptive:
            q=np.exp(logp-logp.max());q=.98*q/q.sum()+.02/n
            v=q@(predictions**2)-(q@predictions)**2
            v[ids]=-np.inf
            i=int(v.argmax())
        else:i=r
        ids.append(i)
        z=observe(i)
        # Allow for unknown approximation error in the candidate bodies, in addition to sensor noise.
        logp-=.5*(predictions[:,i]-z)**2/(.84**2)
    return int(logp.argmax()),ids

def predict(library,pool,observe,adaptive=True):
    """library consists of pairs (executable Rewrite, executable Primitive)."""
    forecasts=np.stack([r.run(f,pool) for r,f in library])
    k,ids=choose(forecasts,observe,adaptive)
    r,t=library[k]
    return rw.Calibrated(r,t),k,ids

def group(g):
    verify()
    from exam import make
    d=json.loads((P/'private'/f'group{g:02d}.json').read_text('utf8'))
    devices=make(g)
    new=[lex.Primitive(t) for t in d['devices'][:12]]
    old=[]
    for i,v in enumerate(devices[:12]):
        x,_,y=data(v[0],g,i,0)
        old.append(lex.legacy(lex.calibrated(x[:48]),y))
    rr=d['rules'][:2]
    choices=[(i,j) for i in range(12) for j in range(2)]
    rows=[]
    for i in range(8,12):
        for j in range(2):
            rng=np.random.default_rng([1205121,g,i,j])
            x=rng.uniform(-1.,1.,(448,8,3))
            noise=rng.normal(0,.35*np.sqrt(2),192)
            sensor=devices[i][j+1]
            order=[choices[k] for k in rng.permutation(24)]
            for arm,bank,rule in [('active',new,'full'),('passive',new,'full'),('removed',new,'full'),
                                ('oldop',old,'full'),('oldall',old,'oldgrammar'),
                                ('scrambled',new,'random'),('oracle',new,'full')]:
                visible=[(a,b) for a,b in order if arm!='removed' or a!=i]
                library=[(rw.Rewrite(**rr[b][rule]),bank[a]) for a,b in visible]
                called=[]
                def observe(k):
                    assert 0<=k<192 and len(called)<8 and k not in called
                    called.append(k)
                    return float(sensor(x[k:k+1])[0]+noise[k])
                if arm=='oracle':
                    k=visible.index((i,j));f=rw.Calibrated(*library[k])
                else:
                    f,k,ids=predict(library,x[:192],observe,arm!='passive')
                    assert len(called)==8 and called==ids
                a,b=visible[k]
                v=f(x[192:]);target=sensor(x[192:])
                rows.append(dict(group=g,device=i-8,context='AB'[j],arm=arm,mae=mae(v,target),
                       identity=int(i==a),apparatus=int(j==b),both=int(i==a and j==b),
                       paid=len(called),selection=a,route=b,queries=' '.join(map(str,called))))
    return rows
def summarize(rows):
    arms=('active','passive','removed','oldop','oldall','scrambled','oracle')
    d={};totals=[];tests=[]
    for c in ('A','B','AB'):
        for arm in arms:
            v=[q for q in rows if q['context'] in c and q['arm']==arm]
            assert len(v)==len(c)*64
            if c=='AB':
                d[arm]=np.array([np.mean([float(r['mae']) for r in v if int(r['group'])==g]) for g in range(16)])
            totals.append(dict(context=c,arm=arm,n=len(v),**{k:np.mean([float(q[k]) for q in v])
                         for k in ('mae','identity','apparatus','both')}))
    ix=np.random.default_rng(127012).integers(0,16,(20000,16))
    for arm in arms[1:5]:
        v=d['active']-d[arm]
        lo,hi=np.quantile(v[ix].mean(1),[.025/4,1-.025/4])
        tests.append(dict(left='active',right=arm,diff=float(v.mean()),lo=float(lo),hi=float(hi)))
    return totals,tests
if __name__=='__main__':
    check=json.loads((P/'recall.json').read_text())
    assert check['hashes']==digest([P/n for n in ('RECALL.md','recall.py','frozen.json')])
    with ProcessPoolExecutor(max_workers=12) as pool:rows=sum(list(pool.map(group,range(16))),[])
    means,tests=summarize(rows)
    for name,table in [('recall',rows),('recall_means',means),('recall_tests',tests)]:csvout(name+'.csv',table)
    for v in means[-7:]:print(v['arm'],round(v['mae'],3),v['both'])
    print(tests)

