"""Fixed Stage 20 learner. A new harness supplies three families and new random draws."""
from attribution import *
import run20 as harness
import score20 as scoring
import importlib

def design(c,g):
    systems=importlib.import_module('panels.'+c).make(g)
    assert len(systems)==9
    rng=sd([216870,ord(c),g])
    indices=[*rng.permutation(4),*rng.permutation(5)+4]
    return [(NAMES[j],systems[j]) for j in indices]

def test_actions(c,g,k,rep,h):
    return sd([216872,ord(c),g,k,rep,h]).uniform(-1,1,(512,h,2))

def observe(f,seed,n):
    assert seed[0]==200538
    return measure(f,[216871,*seed[1:]],n)

def predict(job):
    # Use the unchanged prediction writer, switching only the data providers.
    harness.curriculum=design
    harness.probes=test_actions
    harness.measure=observe
    return harness.run(job)

def evaluate(job):
    scoring.curriculum=design
    scoring.probes=test_actions
    return scoring.score(job)

def files():
    assert check()[0]=='e70800ef4f44c8aa1f013f5901d1d41a401dc3d95235482dfd1f5b92b74d16d9'
    assert sha(D/'PLAN.md')=='38d4100ae7cc01beb21d07bdfbe6f198357da3962adef1f1abe650852dc17408'
    sources=['PLAN.md','replicate.py','attribution.py','estimate.py']+['panels/'+c+'.py' for c in 'ijk']
    return {**{s:sha(D/s) for s in sources},'stage20':check()}

def sanity():
    for c in 'ijk':
        scales=[]
        for g in range(16):
            v=dict(design(c,g))
            assert set(v)==set(NAMES)
            x=sd([216874,ord(c),g]).uniform(-1,1,(128,32,2))
            for h in (0,8,32):
                y={key:f(x[:,:h]) for key,f in v.items()}
                for k,a in y.items():
                    assert a.shape==(128,5) and np.isfinite(a).all()
                    np.testing.assert_allclose(a[:5],v[k](x[:5,:h]),atol=1e-10,rtol=1e-10)
                    if h==8:scales.append(float(np.mean((a-v[k](x[:,:0]))**2)**.5))
                assert np.array_equal(y['return'],y['abcd'[g%4]])
                if h:
                    assert len({np.round(y[k],9).tobytes() for k in y if k!='return'})==8
        print(c, 'RMS range',min(scales),max(scales))

def listjobs(home):
    return [(str(home),rep,c,g) for g in range(16) for c in 'ijk' for rep in ('three','replica')]
def tree(home):
    return {p.relative_to(home).as_posix():sha(p) for _,rep,c,g in listjobs(home)
             for p in [home/rep/(c+str(g))/f for f in ('log.jsonl','obs.npz','pred.npz')]}

def execute(home,workers):
    stamp=files()
    home.mkdir(exist_ok=False,parents=True)
    (home/'design.json').write_text(encode(stamp),encoding='utf8')
    work=listjobs(home)
    start=time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i,res in enumerate(pool.map(predict,work),1):
            if i%12==0:print('prediction',i,round(time.time()-start,1),flush=True)
    assert stamp==files()
    manifest=tree(home)
    assert len(manifest)==288
    (home/'forecasts.lock').write_text(encode(manifest),encoding='utf8')
    print('sealed',sha(home/'forecasts.lock'),flush=True)

def grade(home,output,workers):
    assert files()==json.loads((home/'design.json').read_text('utf8'))
    assert tree(home)==json.loads((home/'forecasts.lock').read_text('utf8'))
    with ProcessPoolExecutor(workers) as pool:
        records=[x for group in pool.map(evaluate,listjobs(home)) for x in group]
    assert files()==json.loads((home/'design.json').read_text('utf8'))
    assert tree(home)==json.loads((home/'forecasts.lock').read_text('utf8'))
    assert len(records)==480 and sum(x['mix'] for x in records)==192
    output.mkdir(exist_ok=True,parents=True)
    write(output/'new_scores.csv',records)
    from estimate import assess
    assess(output)
    import shutil
    for n in ('design.json','forecasts.lock'):shutil.copyfile(home/n,output/n)

if __name__=='__main__':
    job=sys.argv[1]
    if job=='sanity':sanity()
    elif job=='run':execute(Path(sys.argv[2]).resolve(),int(sys.argv[3]))
    elif job=='grade':grade(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),int(sys.argv[4]))
    else:raise ValueError(job)
