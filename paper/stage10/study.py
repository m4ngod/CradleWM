"""Full matched-observation experiment. See protocol.md before interpreting results."""
from runtime import *
from model import run,export_shape,scores,Proposal
from dataclasses import asdict
def stamp():
    names=['runtime.py','sites10.py','model.py','growth.py','protocol.md','study.py','analysis10.py','rival.py','RIVAL.md']
    for sub in ('bridge','challenge'):
        names.extend([sub+'/'+q for q in ('worlds.py','lock.json','METHODS.md','selftest.py')])
    names+=sorted(f.relative_to(P).as_posix() for f in (P/'previous').rglob('*') if f.is_file() and f.suffix in ('.py','.json'))
    return digest(names)
def check():verify('locked.json',stamp())
def group(g):
    check()
    from bridge import worlds as b
    from challenge import worlds as a
    data=b.make(g)
    out=[];shapes=[]
    def one(d,j,s,n=48,bank=None):
        pred,meta=run(d,n,bank)
        r=dict(group=g,role=s,law=d['name'],j=j,cost=n+16,meta=meta,results=scores(d,pred,meta))
        out.append(r)
        return r,pred
    for j,d in enumerate(data['source']):
        row,pred=one(d,j,'source')
        if row['meta']['used']['grow']:
            u,index=export_shape(pred['grow'])
            row['curve']=asdict(u);row['lift']=index
            shapes.append((j,u))
    # Random order, no source IDs in the learner.
    np.random.default_rng([188132,g]).shuffle(shapes)
    for role in ('target','altered','control'):
        for j,d in enumerate(data[role]):
            cold,_=one(d,j,role)
            small,p=one(d,j,role,24,[u for _,u in shapes])
            if small['meta']['used']['memory']:small['matched']=int(shapes[p['memory'].source][0]==j)
            small['available']=int(any(i==j for i,_ in shapes))
    for j,d in enumerate(a.make(g)):one(d,j,'challenge')
    assert len(out)==29
    return out
def read():
    return [r for i in range(32) for r in json.loads((P/'private'/f'base_{i}.json').read_text())]
def study(workers):
    check()
    jobs=[g for g in range(32) if not (P/'private'/f'base_{g}.json').exists()]
    t=time.time()
    with ProcessPoolExecutor(workers) as ex:
        for g,rows in zip(jobs,ex.map(group,jobs)):
            write(P/'private'/f'base_{g}.json',rows)
            print(g+1,round(time.time()-t,2),flush=True)
    from analysis10 import analyze
    analyze(read())
if __name__=='__main__':
    if sys.argv[1]=='lock':
        z=stamp()
        assert z['bridge/worlds.py']=='23c948bb62b258966c5f67a613cc7bcc23b9d1461ff7c753ff0970292a195c6a'
        assert z['challenge/worlds.py']=='6ef95cb591e29d113f2a6f3b6e612eb2df543a19ae2bbf05d19f0a59e540e34d'
        assert z['rival.py']=='ccd2b2017ce4be0ea2fb88dc023638b8d8b7fb54caf7fb022c95b21f15066b3c'
        freeze('locked.json',z)
    else:study(int(sys.argv[1]))
