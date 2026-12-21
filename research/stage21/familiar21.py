"""Exploratory transfer on all four development families. Never pool with new data.
Short curriculum reuses old generators with fresh actions, order and noise.
The last device N is B from the old panel, different from C but related to A.
"""
from run21 import *
import run21,score21
def oldseq(c,g):
    w=importlib.import_module('history.panel_'+c).make(g)
    seq=list(zip('ACDRN',[w[i] for i in [0,6,7,10,1]]))
    order=np.random.default_rng([219100,ord(c),g]).permutation([3,4])
    return seq[:3]+[seq[i] for i in order]
def generate(job):
    run21.curriculum=oldseq
    return run21.run(job)
def evaluate(job):
    score21.curriculum=oldseq
    return score21.evaluate(job)
if __name__=='__main__':
    locks=verify()
    root=Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=False)
    items=[(root,c,g,r) for g in range(8) for c in 'abcd' for r in range(2)]
    def hashes():
        return {p.relative_to(root).as_posix():sha(p) for _,c,g,r in items for p in
            [root/(c+str(g)+'_'+str(r))/f for f in ['obs.npz','pred.npz','log.jsonl']]}
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for i,v in enumerate(pool.map(generate,items),1):
            if i%16==0:print('development',i,flush=True)
        before=hashes()
        (root/'forecasts.lock').write_text(dump(before),encoding='utf8')
        rows=[v for z in pool.map(evaluate,items) for v in z]
    assert len(rows)==320 and hashes()==before and verify()==locks
    save(Path(sys.argv[3]),rows)
    index={(x['stream'],x['repeat'],x['role']):x for x in rows}
    for c in 'abcd':
        print(c)
        for rep in [0,1]:
            z=[(index[c+str(g),rep,'C'],index[c+str(g),rep,'R']) for g in range(8)]
            print('num, discovered, confirmed, reuse, strict, joint',
                  [sum(x[k] for x,y in z) for k in ('numeric','discovery','confirmed')],
                  [sum(y[k] for x,y in z) for k in ('reuse_c','transfer')],sum(x['confirmed']*y['transfer'] for x,y in z))
