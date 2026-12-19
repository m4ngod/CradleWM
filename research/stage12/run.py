"""CWM12. Python 3.13 + NumPy. Exam code is only imported inside the evaluator."""
import os,sys,time,json,csv,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(P/'tmp')
import numpy as np
import lexicon as lex, rewrite as rw, baselines, paired, stats
from baselines import incumbent
def encode(d):
    return json.dumps(d,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False)
def digest(files):
    return {p.relative_to(P).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
def subtree(d):
    return [p for p in (P/d).rglob('*') if p.is_file() and '__pycache__' not in str(p)]
def snapshot():
    return digest([P/s for s in ['cradle12.py','lexicon.py','rewrite.py','run.py','PLAN.md']]+
                  sum([subtree(s) for s in ['paired','baselines','stats','prior']],[]))
def verify(exam=True):
    if not __debug__:raise RuntimeError('Assertions required')
    assert snapshot()==json.loads((P/'frozen.json').read_text())['hashes']
    if exam:
        m=json.loads((P/'exam.json').read_text())
        assert m['hashes']==digest(subtree('exam')) and m['prior']==digest([P/'frozen.json'])
def csvout(name,rows):
    with (P/'results'/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def design(g,i,c):
    rng=np.random.default_rng([1271011,g,i,c])
    x=rng.uniform(-1,1,(320,8,3))
    if c==0:
        # Stratified marginal dials on the source only. All methods see the same design.
        for a in range(2):x[:48,-1,a]=-1+(rng.permutation(48)+rng.random(48))/24
    return x,rng.normal(0,.35*np.sqrt(2),64)
def data(fn,g,i,c):
    x,e=design(g,i,c)
    y=fn(x[:48])+e[:48]
    assert y.shape==(48,) and np.isfinite(y).all()
    return x,e,y
def zero(x):return np.zeros(len(x))
def mae(a,b):return float(np.mean(abs(a-b)))
def fit_source(fn,g,i,book,is_demo):
    x,e,y=data(fn,g,i,0)
    rx=x[48:64]
    gate=lex.qualify(x[:48],y,rx)
    if not is_demo:prev=baselines.fit(x[:48],y,rx)
    ry=fn(rx)+e[48:]
    op,old,add,proposal,log=gate(ry)
    if log['installed']:op=book.get(book.add(op))
    models=dict(chosen=op,old=old,additive=add,proposed=proposal)
    src=None
    if not is_demo:
        ref=prev(ry)
        src=ref['source']
    test=x[64:];truth=fn(test)
    metrics={k:mae(m.apply(test),truth) for k,m in models.items()}
    if not is_demo:
        for k in ['cwm11','h']:metrics[k]=mae(ref[k](test),truth)
    return dict(x=x[:64],y=np.r_[y,ry],models=models,src=src,metrics=metrics,log=log)
def train(demos,g,c):
    # Obtain exactly 48 labelled observations of each historic calling context.
    pairs=[]
    for i,(dev,fn) in enumerate(demos):
        x,_,y=data(fn,g,i,c)
        pairs.append((dev['x'],dev['y'],x[:48],y))
    def compile(key,offset=0):
        return rw.teach([(demos[(j+offset)%8][0]['models'][key],u,v) for j,(_,_,u,v) in enumerate(pairs)])
    rules=dict(full=compile('chosen'),oldgrammar=compile('old'),shuffled=compile('chosen',3))
    rules['random']=rules['full'].placebo()
    return rules,pairs
def forecast(source,wrong,rules,pairs,x,y,rx):
    m=source['models'];op=m['chosen']
    F=rw.matrix(op,x)
    cold=rw.compiler(F,x,y,False);single=rw.narrow(F,y)
    p=paired.fit(pairs,source['x'],source['y'],x,y)
    a=rules['full']
    offers=dict(full=a.calibrate(op,x,y),closed=rw.Calibrated(single,op),scratch=rw.Calibrated(cold,op),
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
def evaluate(g,devices):
    assert len(devices)==14 and all(len(v)==4 for v in devices)
    language=lex.Language();frozen={};history=[]
    def register(i):
        d=fit_source(devices[i][0],g,i,language,i<8)
        if d['log']['installed']:
            op=d['models']['chosen'];frozen[op.id]=op.array.copy()
        history.append(dict(index=i,count=len(language.entries),state=language.check()))
        return d
    # No held-out sensor in training of the two higher-order rules or the negative control.
    sources=[register(i) for i in range(8)]
    curricula=[train([(d,devices[i][c]) for i,d in enumerate(sources)],g,c) for c in (1,2,3)]
    commit=lex.fingerprint([{k:q.export() for k,q in prog.items()} for prog,_ in curricula])
    sources.extend(register(i) for i in range(8,14))
    logs=[];rows=[]
    for j,dev in enumerate(sources[8:]):
        i=8+j
        wrong=sources[8+(j+1)%4] if j<4 else sources[8]
        for c,(rules,pairs) in enumerate(curricula,1):
            fn=devices[i][c];x,e,y=data(fn,g,i,c);rx=x[48:64]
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
def group(g):
    verify()
    from exam import make
    out=evaluate(g,make(g))
    path=P/'private'/f'group{g:02d}.json'
    with path.open('x',encoding='utf8') as f:f.write(encode(out))
    return g
def aggregate():
    verify()
    records=[];source=[];rules=[];libraries=[];journey=[]
    for i in range(16):
        t=json.loads((P/'private'/f'group{i:02d}.json').read_text('utf8'))
        assert t['group']==i and lex.fingerprint(t['rules'])==t['commit']
        records.extend(t['rows'])
        source.extend(dict(group=i,**r) for r in t['source'])
        for j,b in enumerate(t['rules']):
            a=rw.Rewrite(**b['full'])
            rules.append(dict(group=i,context='ABC'[j],terms=len(a.trees),formula=' + '.join(
                f'{w:+.4f}*{rw.describe(v)}' for w,v in zip(a.weights,a.trees)),intercept=a.bias))
        libraries.append({k:t[k] for k in ('group','devices','rules','commit','history')})
        journey.extend(dict(group=i,**r) for r in t['history'])
    target=P/'results';target.mkdir(exist_ok=True)
    stats.analyze(records,target)
    for name,L in [('scores',records),('acquisition',source),('rules',rules),('growth',journey)]:
        # Historical demonstration sources do not run the old full predictors.
        if name=='acquisition':
            for q in L:
                for k in ('cwm11','h'):q.setdefault(k,'')
        csvout(name+'.csv',L)
    (target/'operators.json').write_text(encode(libraries),encoding='utf8')
    print('Scored',len(records),'source objects',len(source))
    print((target/'primary.csv').read_text())
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':verify((P/'exam.json').exists());print('Verified',len(snapshot()),'frozen files')
    elif mode=='score':aggregate()
    elif mode=='run':
        verify()
        (P/'private').mkdir(exist_ok=True)
        assert not list((P/'private').glob('group*.json'))
        start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=int(sys.argv[2]) if len(sys.argv)>2 else 16) as ex:
            for job in as_completed([ex.submit(group,g) for g in range(16)]):
                print('group',job.result(),'completed',round(time.perf_counter()-start,1),flush=True)
        aggregate()
    else:raise ValueError(mode)

