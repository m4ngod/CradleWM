from order.study import evaluate,write,model
from run import *
from order.study import check as earlier
from last import fresh
D=P/'last'
def inputs():
    earlier('E')
    return digest([P/'order/sealed.json',P/'useful.py',P/'policy_check.py',D/'PLAN.md',D/'study.py',D/'fresh.py',D/'__init__.py'])
def check(mode):
    assert mode=='F' and inputs()==json.loads((D/'sealed.json').read_text())['hashes']
    assert digest(subtree('final_exam'))==json.loads((D/'exam.json').read_text())['hashes']
def new_devices(g,mode):
    assert mode=='F'
    from final_exam import make
    return make(g+64,fresh.make(g+64))
def work(mode,g):
    check(mode)
    t=evaluate(g,new_devices(g,mode),64)
    with (P/'private'/f'{mode}{g:02d}.json').open('x',encoding='utf8') as f:f.write(encode(t))
    return g
def secondary(rows):
    cell={(q['group'],q['context'],q['device'],q['arm']):float(q['mae']) for q in rows}
    rng=np.random.default_rng(128142)
    group=rng.integers(0,16,(20000,16))
    def comparison(g,c,j):
        return float(cell[g,c,j,'full']-cell[g,c,j,arm])
    out=[]
    for arm in ('previous','unsorted','new_search','aligned'):
        d=np.array([np.mean([comparison(g,c,j) for c in 'AB' for j in range(4)]) for g in range(16)])
        lo,hi=np.quantile(d[group].mean(1),[.025/4,1-.025/4])
        out.append(dict(left='full',right=arm,diff=d.mean(),lo=lo,hi=hi,win=int(hi<0)))
    return out
def summarize(mode):
    check(mode)
    dest=P/'results'/mode;dest.mkdir(exist_ok=True)
    S=[];L=[];profiles=[];surfaces=[]
    for g in range(16):
        q=json.loads((P/'private'/f'{mode}{g:02d}.json').read_text('utf8'))
        assert q['group']==g and q['commit']==lex.fingerprint(q['rules'])
        S+=q['rows'];L.append({k:q[k] for k in ['group','devices','rules','history','commit']})
        for v in q['source']:
            v.setdefault('h','');v.setdefault('cwm11','')
            surfaces.append(dict(group=g,**v))
        for j,d in enumerate(q['rules']):
            r=d['full']
            profiles.append(dict(group=g,context='ABC'[j],rank=int('modulation' in r),frame=encode(r['frame']),
                   weights=encode(r.get('weights',[])),modulation=encode(r.get('modulation',[]))))
    a=stats.analyze(S,dest)
    supp=secondary(S)
    write(dest,'extra',supp)
    write(dest,'scores',S);write(dest,'acquisition',surfaces);write(dest,'profiles',profiles)
    (dest/'operators.json').write_text(encode(L),encoding='utf8')
    print(mode,len(S))
    for z in a['rates']:
        if z['kind']=='transfer':print(z['context'],z['R_count'],z['P_count'],z['strict_count'])
    for z in a['primary']+supp:print(z['right'],*[round(float(z[k]),4) for k in ('diff','lo','hi')])
if __name__=='__main__':
    mode=sys.argv[1];assert mode=='F';check(mode)
    if sys.argv[2]=='run':
        (P/'private').mkdir(exist_ok=True)
        assert not list((P/'private').glob(mode+'*.json'))
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=16) as ex:
            for u in as_completed([ex.submit(work,mode,g) for g in range(16)]):
                print(u.result(),end=' ',flush=True)
        print('seconds',round(time.perf_counter()-start,1))
    summarize(mode)

