"""Rebuild the decisions using observations only. Simulators are not imported."""
from score20 import *
from learner20 import choose,competition
from tempfile import TemporaryDirectory
def lines(f):return [json.loads(s) for s in f.read_text(encoding='utf8').splitlines()]
def compare(a,b):
    assert len(a)==len(b)
    for r,s in zip(a,b):
        assert r.keys()==s.keys()
        for k in r:
            if str(r[k])!=str(s[k]):
                assert abs(float(r[k])-float(s[k]))<1e-10,(k,r[k],s[k])
def measure_cost(folder,repeat=False):
    seals=json.loads((folder/'forecasts.lock').read_text())
    names=set()
    visits=0;cases=0;total=0;rot=[]
    bank={}
    for _,q,c,g in jobs(folder):
        sid=c+str(g)
        d=folder/q/sid
        for name in ('obs.npz','log.jsonl','pred.npz'):
            file=d/name;key=file.relative_to(folder).as_posix()
            names.add(key)
            if name!='pred.npz' or file.exists():assert sha(file)==seals[key]
        hist=[]
        logs=lines(d/'log.jsonl')
        assert len(logs)==9
        with np.load(d/'obs.npz',allow_pickle=False) as z:
            assert len(z.files)==27
            for k,t in enumerate(logs):
                n=12 if k<4 else CONDITIONS[q][0]
                assert n==t['n'] and t['visit']==k
                assert hist==t['inputs']
                hist.append(t['stored'])
                r,u,y=[z[str(k)+a] for a in 'ruy']
                assert t['obs']==digest([r,u,y]) and y.shape==(n,8,5) and r.shape==(4,5)
                assert np.isfinite(y).all() and np.isfinite(r).all()
                np.testing.assert_array_equal(u,sd([200538,ord(c),g,k,CONDITIONS[q][1],33]).uniform(-1,1,(n,8,2)))
                if q=='three':bank[sid,k]=digest([r,u,y])
                if q=='six':
                    m=12 if k<4 else 3
                    assert digest([r,u[:m],y[:m]])==bank[sid,k]
                visits+=1;total+=4+8*n
                if 'rotation_delta' in t:rot.append(t['rotation_delta'])
                alt=t['menu'];assert all(np.isfinite(x['risk']) for x in alt)
                assert all(0<=i<k for v in alt for i in v['src'])
                both=[x for x in alt if x['name'] in PAIR]
                cases+=len(both)
                single=[x for x in alt if x['name'] not in PAIR]
                assert len(both)==3*k*(k-1)
                assert len({(x['name'],*x['src']) for x in both})==len(both)
                def select2(choices):
                    first=min(single,key=lambda x:x['risk'])
                    if choices:
                        second=min(choices,key=lambda x:x['risk'])
                        if second['risk']<.96*first['risk']-.002:return second
                    return first
                assert select2(both)==t['chosen']
                for ctrl,keep in [('single',()),('direct',('raw',)),('rewire',('raw','wire')),('narrow',('bridge',))]:
                    # The rewiring arm puts raw first, an exact tie keeps raw.
                    assert select2([v for method in keep for v in both if v['name']==method])==t['controls'][ctrl]
                for i,v in t['exclusions'].items():
                    assert select2([w for w in both if int(i) not in w['src']])==v
    assert names==set(seals) and visits==864 and len(rot)==192 and max(rot)<1e-8
    print('PASS measurements',visits,'visits;',total,'vectors;',cases,'pair candidates; max rotation delta',max(rot))
def replay(job):
    root,q,c,g=job
    d=Path(root)/q/(c+str(g))
    a=CradleWM()
    with np.load(d/'obs.npz',allow_pickle=False) as z:
        for k,t in enumerate(lines(d/'log.jsonl')):
            w=a.learn(*[z[str(k)+f] for f in 'ruy'])
            assert encode(w.meta())==encode(t['chosen'])
            assert a.inputs==t['inputs'] and a.bank[-1].fingerprint()==t['stored']
            assert encode([b.meta() for b in a.single+a.pairs])==encode(t['menu'])
            assert encode({key:v.meta() for key,v in a.ctrl.items()})==encode(t['controls'])
            assert encode({str(key):v.meta() for key,v in a.reject.items()})==encode(t['exclusions'])
            if w.name=='bridge':np.testing.assert_allclose(t['matrix'],w.model.link,rtol=1e-12,atol=1e-12)
    return len(a.bank)+1
def verify_tables(folder,res):
    receipt=json.loads((res/'inputs.json').read_text())
    assert receipt==dict(locks=check(),predictions=sha(folder/'forecasts.lock'))
    rows=read(res/'scores.csv')
    assert len(rows)==len({(r['condition'],r['stream'],r['visit']) for r in rows})==480
    for r in rows:
        log=lines(folder/r['condition']/r['stream']/'log.jsonl')[int(r['visit'])]
        assert r['method']==log['chosen']['name'] and r['source']==','.join(map(str,log['chosen']['src']))
        assert abs(float(r['gain'])-float(r['single8'])+float(r['cwm8']))<1e-10
        if r['used']=='0':
            for h in ('8','32'):assert r['cwm'+h]==r['single'+h]
    with TemporaryDirectory(dir=P/'tmp') as t:
        summarize(rows,Path(t))
        for name in ('summary.csv','primary.csv'):compare(read(res/name),read(Path(t)/name))
    print('PASS all aggregates, 12 primary comparisons and 480 scored visits')
if __name__=='__main__':
    check()
    directory=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else P/'evidence'
    measure_cost(directory)
    verify_tables(directory,P/'results'/'main')
    if '--replay' in sys.argv:
        with ProcessPoolExecutor(max_workers=10) as pool:
            print('PASS reconstructed decisions',sum(pool.map(replay,jobs(directory))))

