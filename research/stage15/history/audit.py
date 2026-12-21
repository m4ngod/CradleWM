"""Retrospective, cold-validated replay. From this directory: python -B audit.py"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import json
from pathlib import Path
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys

from fragments import Formula, S14, prepare, np, depth
from lock14 import evidence
from force_replay import tasks, RESULTS

P = Path(__file__).resolve().parent
is_deep = lambda row: int(row["depth"]) >= 2
methods = ('whole','permuted','parts','blind')


def rows(fn):
    with fn.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def write(fn, items):
    with (P/fn).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def seal(create):
    paths = [P/n for n in ('PLAN.md','fragments.py','audit.py')]
    paths += [S14/'force_replay.py', S14/'exam.lock', S14/'learner.lock']
    paths += [RESULTS/n for n in ('scores.csv','decisions.jsonl','inputs.json','replay.csv','rebind.csv')]
    def relative(f):
        return f.name if f.parent==P else 'stage14/'+f.relative_to(S14).as_posix()
    book = {relative(f):sha256(f.read_bytes()).hexdigest() for f in paths}
    frozen = P/'audit.lock'
    if create:
        with frozen.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(book,indent=2,sort_keys=True)+'\n')
    if json.loads(frozen.read_text('utf8')) != book:
        raise RuntimeError('File mismatch in historical replay')
    print('Local plan and inputs',sha256(frozen.read_bytes()).hexdigest())


def paired_key(row):
    # The historical rebind.csv has family but no mechanism index.
    return int(row['group']),row['family']


def margin(m,v):
    return int(m<=min(.9*v,v-.05))


def run_one(task):
    from exam14 import make
    item,donors = task
    g,j,source,log,row = item
    family, _, sensor = make(g)[j]
    rng = np.random.default_rng([14261220, g, j, 1])
    x = rng.uniform(-1,1,(464,8,3))
    noise = rng.normal(0.,.35*np.sqrt(2),208)
    indices = log['requested']
    assert len(set(indices))==len(indices)==64
    assert indices[48:]==list(range(192,208)) and all(0<=i<192 for i in indices[:48])
    def observe(ids):
        return np.array([sensor(x[i:i+1])[0]+noise[i] for i in ids])
    keys = Formula.restore(source['program']).keys
    altkeys = [Formula.restore(p['program']).keys for group,case,p in donors]
    finish = prepare(x[indices[:48]],observe(indices[:48]),x[192:208],keys,altkeys)
    allowed,base,candidates,selected,passes = finish(observe(indices[48:]))
    assert allowed==log['prior']['accepted']
    assert passes['cold']==log['cold']['accepted']
    np.testing.assert_allclose(candidates["cold"].score,log['cold']['score'],atol=1.e-10,rtol=1.e-10)
    assert candidates['cold'].keys==Formula.restore(log['cold']['program']).keys
    assert selected["whole"]==(log['cwm']['tag']=='reuse')
    target = x[208:]
    pred = {k:c.predictor(target) for k,c in candidates.items()}
    fallback = base(target)
    truth = sensor(target)
    mae = lambda y:float(np.abs(y-truth).mean())
    raw = {k:mae(v) for k,v in pred.items()}
    old = mae(fallback)
    guarded = {k:raw[k] if passes[k] else old for k in candidates}
    cold = guarded['cold']
    rec = dict(group=g,mechanism=j,family=family,depth=max(depth(e) for _,e in keys),
               old=old,cold_raw=raw['cold'],cold=cold)
    records = []
    for k,c in candidates.items():
        if k=='cold':
            continue
        admit = int(selected[k] and passes[k])
        value = guarded[k] if selected[k] else cold
        fields = dict(terms=c.count,selected=int(selected[k]),forced_pass=int(passes[k]),
                      accepted=admit,deep_used=admit*int(c.deep>0),raw=raw[k],forced_review=guarded[k],
                      deployed=value,useful=admit*margin(value,cold),harm=margin(cold,value))
        if k.startswith('other'):
            sg,sj,_ = donors[int(k[5:])]
            records.append(dict(group=g,mechanism=j,family=family,donor_group=sg,
                                donor_mechanism=sj,cold=cold,**fields))
        else:
            rec.update({k+'_'+name:v for name,v in fields.items()})
    best=min(cold,rec["whole_deployed"],rec["permuted_deployed"],rec["blind_deployed"])
    rec['strict']=rec['parts_deep_used']*margin(rec['parts_deployed'],best)
    np.testing.assert_allclose([old,cold,rec['whole_deployed']],
                               [float(row[k]) for k in ('old','cold','cwm')],rtol=1.e-10,atol=1.e-10)
    audit=dict(group=g,mechanism=j,source=keys,score_cold=candidates['cold'].score,
               routes={k:dict(score=candidates[k].score,program=candidates[k].predictor.export())
                       for k in methods})
    return rec,records,audit


def aggregate(detail,wrong,full):
    summaries=[]
    for label,a in [('deep13',[r for r in detail if is_deep(r)]),('eligible25',detail),('all64',detail)]:
        rest = [float(r['cold']) for r in full if int(r['source_present'])==0] if label=='all64' else []
        n=len(a)+len(rest)
        assert n=={'deep13':13,'eligible25':25,'all64':64}[label]
        cold = np.mean([r['cold'] for r in a]+rest)
        for k in methods:
            sums = {f:sum(r[k+'_'+f] for r in a) for f in ('selected','accepted','deep_used','useful','harm')}
            val = np.mean([r[k+'_deployed'] for r in a]+rest)
            summaries.append(dict(sample=label,method=k,n=n,
                                  raw_eligible=np.mean([r[k+'_raw'] for r in a]),
                                  forced_review_eligible=np.mean([r[k+'_forced_review'] for r in a]),
                                  deployed=val,cold=cold,delta=val-cold,**sums))
    assert len(wrong)==156
    assert all(sum(paired_key(other)==paired_key(r) for other in wrong)==12
               for r in detail if is_deep(r))
    means={f:sum(r[f] for r in wrong)/12 for f in ('selected','accepted','deep_used','useful','harm')}
    v = lambda key: np.mean([r[key] for r in wrong])
    summaries.append(dict(sample='deep13',method='other_mean',n=13,
                          raw_eligible=v('raw'),forced_review_eligible=v('forced_review'),
                          deployed=v('deployed'),cold=v('cold'),delta=v('deployed')-v('cold'),**means))
    return summaries


def main(workers=4):
    if not __debug__:
        raise RuntimeError('Use assertions')
    seal(False)
    items=list(tasks())
    donors=[(g,j,s) for g,j,s,_,_ in items if s['composite']]
    assert len(donors)==13 and len(items)==25
    full=[r for r in rows(RESULTS/'scores.csv') if r['role']=='target' and r['policy']=='active']
    assert len(full)==64 and len({paired_key(r) for r in full})==64
    cases=[(it,[d for d in donors if d[:2]!=it[:2]] if it[2]['composite'] else []) for it in items]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res=list(pool.map(run_one,cases))
    detail=[t[0] for t in res]
    wrong=[r for t in res for r in t[1]]
    # Reproduce all historic reference values before writing new scores.
    for fn,keymap in [('replay.csv',dict(raw='whole_raw',reviewed='whole_forced_review',cold='cold')),
                      ('rebind.csv',dict(raw_rebound='permuted_raw',deployed='permuted_deployed',
                                         selected='permuted_selected',admitted='permuted_accepted'))]:
        old={paired_key(row):row for row in rows(RESULTS/fn)}
        assert len(old)==25
        for r in detail:
            for a,b in keymap.items():
                np.testing.assert_allclose(r[b],float(old[paired_key(r)][a]),rtol=1.e-10,atol=1.e-10)
    summary=aggregate(detail,wrong,full)
    seal(False)
    write('scores.csv',detail)
    write('donors.csv',wrong)
    write('summary.csv',summary)
    (P/'proposals.json').write_text(json.dumps([t[2] for t in res],indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('verified 25 exact reference comparisons and 13 x 12 other-source replays')
    print('strict in 13 / all:',sum(r['strict'] for r in detail if is_deep(r)),sum(r['strict'] for r in detail))
    for m in summary:
        print(m['sample'],m['method'],[round(m[f],5) for f in ['raw_eligible','forced_review_eligible','deployed','cold']],
              'selected, admitted, deep, useful, harm',[round(m[f],3) for f in ['selected','accepted','deep_used','useful','harm']])


if __name__=='__main__':
    if '--freeze' in sys.argv:
        evidence()
        evidence(exam=True)
        seal(True)
    else:
        main(int(sys.argv[1]) if len(sys.argv)>1 else 4)
