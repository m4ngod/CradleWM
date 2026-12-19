from run import *
from next.study import check as earlier,write
from order import model,fresh
from unseen import make
D=P/'order'
def inputs():
    earlier('D')
    return digest([P/'next/sealed.json',P/'next/unseen.json',D/'PLAN.md',D/'study.py',D/'fresh.py',D/'model.py',D/'__init__.py'])
def check(mode):
    assert mode=='E' and inputs()==json.loads((D/'sealed.json').read_text())['hashes']
def train(demos,g,c):
    # Obtain exactly 48 labelled observations of each historic calling context.
    pairs=[]
    for i,(dev,fn) in enumerate(demos):
        x,_,y=data(fn,g,i,c)
        pairs.append((dev['x'],dev['y'],x[:48],y))
    def compile(key,offset=0):
        return model.fit([(demos[(j+offset)%8][0]['models'][key],u,v) for j,(_,_,u,v) in enumerate(pairs)])
    chosen,prev,proposed,info=compile('chosen')
    rank=isinstance(chosen,model.Rank)
    rules=dict(full=chosen,previous=prev,unsorted=chosen.chronological() if rank else chosen,
               oldgrammar=compile('old')[0],shuffled=compile('chosen',3)[0])
    if rank:
        rules['random']=model.Rank(np.roll(np.asarray(chosen.frame),1,axis=1).tolist(),chosen.modulation,chosen.weights,chosen.bias,True)
    else:rules['random']=chosen.placebo()
    return rules,pairs
def forecast(source,wrong,rules,pairs,x,y,rx):
    m=source['models'];op=m['chosen']
    F=rw.matrix(op,x)
    cold=rw.compiler(F,x,y,False);single=rw.narrow(F,y)
    p=paired.fit(pairs,source['x'],source['y'],x,y)
    a=rules['full']
    single_training=model.fit([(op,x,y)])[0]
    G=np.array(a.frame)
    def remap(u):
        return np.clip(u@np.vstack([G,np.cross(G[0],G[1])]).T,-1.,1.)
    adaptor=paired.fit([(xs,ys,remap(xt),yt) for xs,ys,xt,yt in pairs],source['x'],source['y'],remap(x),y)
    offers=dict(previous=rules['previous'].calibrate(op,x,y),unsorted=rules['unsorted'].calibrate(op,x,y),
       new_search=rw.Calibrated(single_training,op),aligned=lambda z:adaptor.predict(remap(z)),full=a.calibrate(op,x,y),closed=rw.Calibrated(single,op),scratch=rw.Calibrated(cold,op),
       random=rules['random'].calibrate(op,x,y),shuffled=rules['shuffled'].calibrate(op,x,y),
       oldop=a.calibrate(m['old'],x,y),simpleop=a.calibrate(m['additive'],x,y),
       wrongop=a.calibrate(wrong['models']['chosen'],x,y),oldgrammar=rules['oldgrammar'].calibrate(m['old'],x,y),
       original_rule=rules['oldgrammar'].calibrate(op,x,y),force=a.calibrate(m['proposed'],x,y),
       paired=p.predict,uncalibrated=rw.Calibrated(a,op),pairedzero=p.zero,
       oldclosed=rw.Calibrated(rw.narrow(rw.matrix(m['old'],x),y),m['old']))
    submit=baselines.fit(x,y,rx,source['src'])
    queued={k:f(rx).copy() for k,f in offers.items()}
    assert all(q.shape==(16,) and np.isfinite(q).all() for q in queued.values())
    info=dict(scratch=cold.export(),closed=single.export(),review=queued,logop=source['log'],
              calibration={k:[v.gain,v.bias] for k,v in offers.items() if isinstance(v,rw.Calibrated)})
    def decide(ry):
        prior=submit(ry)
        base=prior['old'];b=base(rx)
        decision={k:incumbent.duel(v,b,ry) for k,v in queued.items()}
        methods={k:(fn if decision[k] else base) for k,fn in offers.items()}
        for k,f in prior.items():
            if callable(f):
                methods[k]=f;decision[k]=prior['log']['won'].get(k,False)
        for k in ('full','oldop','closed','scratch','paired','uncalibrated','pairedzero','wrongop','shuffled'):
            methods['raw_'+k]=offers[k];decision['raw_'+k]=False
        info.update(ry=ry,base=b,decision=decision,prior=prior['log'])
        return methods,info
    return decide
def evaluate(g,devices,offset):
    assert len(devices)==14 and all(len(v)==4 for v in devices)
    language=lex.Language();frozen={};history=[]
    def register(i):
        d=fit_source(devices[i][0],g+offset,i,language,i<8)
        if d['log']['installed']:
            op=d['models']['chosen'];frozen[op.id]=op.array.copy()
        history.append(dict(index=i,count=len(language.entries),state=language.check()))
        return d
    # No held-out sensor in training of the two higher-order rules or the negative control.
    sources=[register(i) for i in range(8)]
    curricula=[train([(d,devices[i][c]) for i,d in enumerate(sources)],g+offset,c) for c in (1,2,3)]
    commit=lex.fingerprint([{k:q.export() for k,q in prog.items()} for prog,_ in curricula])
    sources.extend(register(i) for i in range(8,14))
    logs=[];rows=[]
    for j,dev in enumerate(sources[8:]):
        i=8+j
        wrong=sources[8+(j+1)%4] if j<4 else sources[8]
        for c,(rules,pairs) in enumerate(curricula,1):
            fn=devices[i][c];x,e,y=data(fn,g+offset,i,c);rx=x[48:64]
            prep=forecast(dev,wrong,rules,pairs,x[:48],y,rx)
            methods,info=prep(fn(rx)+e[48:])
            common=dict(group=g,device=j,kind='transfer' if j<4 else ('simple' if j==4 else 'null'),
                        context='ABC'[c-1])
            tx=x[64:];true=fn(tx)
            assert true.shape==(256,) and np.isfinite(true).all()
            metrics={};cache={}
            for arm,f in methods.items():
                if id(f) not in cache:cache[id(f)]=f(tx)
                v=cache[id(f)]
                assert v.shape==true.shape and np.isfinite(v).all()
                rows.append(dict(**common,arm=arm,mae=mae(v,true),hit=int(np.linalg.norm(v-true)<=.2*np.linalg.norm(true)),
                    adopted=int(info['decision'][arm]),prediction=hashlib.sha256(v.astype('<f8').tobytes()).hexdigest()))
            logs.append(dict(**common,**info))
    # Verify independent deserialization and numeric immutability of old vocabulary entries.
    replay=lex.Language(json.loads(encode(language.export())))
    assert language.check()==replay.check() and len(frozen)==len(replay.entries)
    assert all(np.array_equal(v,replay.get(k).array) for k,v in frozen.items())
    rr=[{k:q.export() for k,q in prog.items()} for prog,_ in curricula]
    assert lex.fingerprint(rr)==commit
    src=[dict(index=i,**z['log'],**z['metrics']) for i,z in enumerate(sources)]
    return dict(group=g,rows=rows,logs=logs,source=src,language=language.export(),history=history,
                devices=[v['models']['chosen'].record for v in sources],rules=rr,commit=commit)

def new_devices(g,mode):
    assert mode=='E'
    return make(g+48,fresh.make(g+48))
def work(mode,g):
    check(mode)
    t=evaluate(g,new_devices(g,mode),48)
    with (P/'private'/f'{mode}{g:02d}.json').open('x',encoding='utf8') as f:f.write(encode(t))
    return g
def secondary(rows):
    cell={(q['group'],q['context'],q['device'],q['arm']):float(q['mae']) for q in rows}
    rng=np.random.default_rng(128142)
    group=rng.integers(0,16,(20000,16))
    def comparison(g,c,j):
        return float(cell[g,c,j,'full']-cell[g,c,j,arm])
    out=[]
    for arm in ('previous','unsorted','new_search','paired'):
        d=np.array([np.mean([comparison(g,c,j) for c in 'B' for j in range(4)]) for g in range(16)])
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
    mode=sys.argv[1];assert mode=='E';check(mode)
    if sys.argv[2]=='run':
        (P/'private').mkdir(exist_ok=True)
        assert not list((P/'private').glob(mode+'*.json'))
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=16) as ex:
            for u in as_completed([ex.submit(work,mode,g) for g in range(16)]):
                print(u.result(),end=' ',flush=True)
        print('seconds',round(time.perf_counter()-start,1))
    summarize(mode)

