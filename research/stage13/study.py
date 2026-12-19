"""Internal prospective bench. All resets and observations run locally."""
from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(exist_ok=True)
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(P/'tmp')
import numpy as np
import time,random,json,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
from discover import Machine,Program,compile_graph,learn,label,A
import value,checks,neural
from analysis13 import write,analyze,R

def hashes(files):
    return {p.relative_to(P).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
def subtree(d):return [p for p in (P/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
def freeze():
    return hashes([P/x for x in ('PLAN.md','discover.py','checks.py','analysis13.py','study.py','value.py')]+subtree('neural'))
def verify(exam=True):
    assert __debug__ and freeze()==json.loads((P/'seal.json').read_text())
    if exam:
        assert hashes([P/'seal.json']+subtree('exam'))==json.loads((P/'exam.json').read_text())
def instrument(g,k):
    from exam import make
    go,out=make(g,k)
    assert 1<=len(go)==len(out)<=16
    assert all(len(r)==5 and all(int(i)==i and 0<=i<len(go) for i in r) for r in go)
    assert all(len(r)==5 and all(int(i)==i and -2<=i<=2 for i in r) for r in out)
    return Machine([list(map(int,t)) for t in go],[list(map(int,t)) for t in out],[])

def fit(m,g,k):
    seed=130701+g*50+k
    def experiment(variant,limit=768):
        rng=random.Random(seed+300)
        def read(w):return m.run(w)[1]+rng.gauss(0,.055)
        return learn(read,seed,budget=limit,variant=variant)
    h,tests,history,log=experiment('adaptive')
    one,_,_,single=experiment('one')
    two,_,_,double=experiment('two')
    large,_,_,rich=experiment('two',4096)
    p=compile_graph(h,tests)
    gru=neural.fit(list(log),np.array(list(log.values()),float),seed)
    key=p.address()
    # Only the scoring path below sees the held-out words.
    rng=random.Random(seed+641500)
    words=[tuple(rng.choices(A,k=n)) for n in (48,96) for _ in range(128)]
    assert not set(words).intersection(log)
    truth=m.predict(words)
    answers=dict(program=p.predict(words),graph=h.predict(words),one=one.predict(words),two=two.predict(words),
                 rich=large.predict(words),gru=[label(y) for y in gru.predict(words)],suffix=checks.suffix_backoff(log,words),
                 erased=[p.step(p.start,w[-1])[1] for w in words])
    assert answers['program']==answers['graph']
    metrics={s:checks.error(y,truth) for s,y in answers.items()}
    pairs,good,swaps,example=checks.twin_check(m,p)
    interventions=[checks.error(checks.freeze(p,words,j),truth) for j in range(len(p.start))]
    decisions=checks.audit(m,p)
    row=dict(group=g,family=k,queries=len(log),actions=sum(map(len,log)),one_paid=len(single),two_paid=len(double),rich_paid=len(rich),
             variables=len(p.start),extra_tests=max(0,len(tests)-5),max_depth=max(map(len,p.probes),default=0),
             pairs=pairs,correct_pairs=good,swaps=swaps,**decisions,**metrics,
             freeze_worse=sum(d>metrics['program'] for d in interventions),program_id=key)
    audit=dict(group=g,family=k,program=p.export(),id=key,graph=h.export(),history=history,tests=tests,
               twin=example,freeze_errors=interventions,neural_prediction=answers['gru'],measurement_sha=hashlib.sha256(
               json.dumps(list(log.items())).encode()).hexdigest())
    return row,audit
def group(g):
    verify()
    devices=[instrument(g,k) for k in range(4)]
    results=[fit(m,g,k) for k,m in enumerate(devices)]
    records=value.evaluate(g,devices[:3])
    return g,results,records
def main():
    verify()
    R.mkdir(exist_ok=True)
    start=time.perf_counter();out={}
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 12) as pool:
        for task in as_completed([pool.submit(group,g) for g in range(16)]):
            g,results,records=task.result()
            out[g]=results,records
            print('finished',g,round(time.perf_counter()-start,1),flush=True)
    rows=[q[0] for g in range(16) for q in out[g][0]]
    programs=[q[1] for g in range(16) for q in out[g][0]]
    events=[q for g in range(16) for q in out[g][1]]
    write(R/'cases.csv',rows);write(R/'events.csv',events)
    (R/'programs.json').write_text(json.dumps(programs,allow_nan=False),encoding='utf8')
    for name,table in analyze(rows,events).items():
        write(R/(name+'.csv'),table)
        for r in table:print(*[round(v,5) if isinstance(v,float) else v for v in r.values()])
if __name__=='__main__':main()
