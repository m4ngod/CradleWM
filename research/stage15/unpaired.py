"""Post-hoc B replay. No edits to the learner or the two original evaluations.

Only an operation's table is handed to fit(). Each target is measured once.
The pooled library is ordered by a hash of table contents before any target
data are drawn. Other-family/same-family singletons are separate replays,
never a test-score selection. Run python -B unpaired.py [worker count].
"""
from run15 import (P, World, Meter, collect, fit, check, assess, write,
                   ProcessPoolExecutor, csv, json, sys, np)

ROOT = P/'results'/'b'
OUTPUT = P/'extra'/'unpaired.csv'


def recorded():
    assert json.loads((ROOT/'inputs.json').read_text('utf8')) == {
        'learner':check(),'exam':check('b')}
    logs=[json.loads(t) for t in (ROOT/'programs.jsonl').read_text('utf8').splitlines()]
    index={tuple(e['index']):e for e in logs}
    with (ROOT/'scores.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    by_slot={(int(r['group']),int(r['slot'])):r for r in rows}
    assert len(index)==len(logs)==128 and len(rows)==len(by_slot)==64
    return index,by_slot


def causal_bank(index,rows):
    # Global bank is for constructing singleton controls only. The pooled
    # policy sees at most the four existing tables from the same group.
    donors={}
    for (g,j),r in rows.items():
        f=index[g,j,'source']['fit']
        assert f['promote']==bool(int(r['promoted'])) and f['reads']==192
        p=World.restore(f['export'])
        assert p.keys()==f['after']
        if f['promote']:
            op=p.law.op
            assert op is not None and op.key==r['key']
            donors[g,j]=op
    assert len({v.key for v in donors.values()})==len(donors)
    return donors


def hit(v,b):
    return int(v<=min(.9*b,b-.05))


def evaluate(g):
    from exam_b import make
    index,rows=recorded()
    bank=causal_bank(index,rows)
    # Order fixed per group, independent of target. Identification is
    # examined after fitting only. No metadata are passed to the controller.
    group=tuple(sorted((op for (sg,sj),op in bank.items() if sg==g),key=lambda op:op.key))
    out=[]
    for j,(name,_,sensor) in enumerate(make(g)):
        ref=rows[g,j]
        log=index[g,j,'target']
        assert name==ref['device']
        seed=[150022,g,j,1]
        meter=Meter(sensor,seed+[0],48)
        data,details=collect(meter,seed+[1],48)
        assert meter.used==48 and details['actions']==int(ref['actions'])
        assert details['queries']==log['fit']['queries']
        # Both B reference arms can be empty. Their emptiness is kept
        # distinct from the approved singleton controls below.
        m0,local_info,choices=fit(data,controls=True)
        assert m0.keys()==choices['local'].keys()
        models={'local':m0,'base':choices['base']}
        used={}
        selected={}
        def run(label,ops):
            w,f=fit(data,library=ops)
            models[label]=w
            used[label]=int(f['choice']=='law-reuse')
            selected[label]=w.law.op.key if used[label] else ''
            if used[label]:
                assert selected[label] in {o.key for o in ops}
            else:
                assert w.keys()==m0.keys()
            return w
        run('pool',group)
        if len(group)>1:
            rev,_=fit(data,library=group[::-1])
            assert rev.keys()==models['pool'].keys(), 'order-sensitive selection'
        run('paired',(bank[g,j],) if (g,j) in bank else ())
        alt=(g,(j+1)%4)
        run('cycle',(bank[alt],) if alt in bank else ())
        remain=tuple(op for op in group if (g,j) not in bank or op.key!=bank[g,j].key)
        run('leave',remain)
        assert models['paired'].keys()==log['fit']['after']
        assert models['cycle'].keys()==log['wrong']['after']
        assert used['paired']==int(ref['reused'])
        assert int(alt in bank)==int(ref['mismatch_available'])
        wrong_by_family={}
        same=[]
        cross=[]
        # Repeated single-table controls provide exactly one approved
        # alternative regardless of whether the original cyclic arm did.
        for addr,op in bank.items():
            if addr==(g,j):
                continue
            label='single_%d_%d'%addr
            run(label,(op,))
            family=rows[addr]['device']
            if family==name:
                same.append(label)
            else:
                wrong_by_family.setdefault(family,[]).append(label)
                if addr[0]==g:
                    cross.append(label)
        assert meter.used==48
        # Test labels only arrive after all fitting and routing.
        values=assess(sensor,seed,models)
        res=dict(scope='case',group=g,device=name,slot=j,
                 approved=int((g,j) in bank),pooled_size=len(group),
                 cycle_available=int(alt in bank),paired_use=used['paired'],
                 pool_use=used['pool'],cycle_use=used['cycle'],
                 leave_use=used['leave'],pool_exact=int(used['pool'] and selected['pool']==ref['key']),
                 same_n=len(same),cross_n=len(cross),
                 other_n=sum(map(len,wrong_by_family.values())))
        pools={'cross':[cross] if cross else [],'same':[same] if same else [],
               'other':list(wrong_by_family.values())}
        def average(lists,fn):
            # Target -> donor family -> individual, even under unequal
            # promotion rates. Each target has equal weight when summarized.
            if not lists:
                return None
            return float(np.mean([np.mean([fn(k) for k in ks]) for ks in lists]))
        for key,lists in pools.items():
            res[key+'_use']=average(lists,lambda k:used[k])
        for h in ('8','32'):
            for key,old in [('paired','model'),('cycle','wrong'),('local','local'),('base','base')]:
                np.testing.assert_allclose(values[key+h],float(ref[old+h]),rtol=1.e-10,atol=1.e-10)
            for k in ('paired','pool','cycle','local','base','leave'):
                res[k+h]=values[k+h]
            for k,lists in pools.items():
                res[k+h]=average(lists,lambda label:values[label+h])
            shared=min(res['base'+h],res['local'+h],res['cycle'+h])
            for key in ('paired','pool'):
                loss=res[key+h]
                res[key+'_strict'+h]=used[key]*hit(loss,shared)
                res[key+'_all_cross'+h]=(used[key]*hit(loss,min([shared]+[values[k+h] for k in cross]))
                    if cross else None)
                # Diagnostic upper bar only. It never selects a donor for the learner.
                res[key+'_all_same_cross'+h]=(used[key]*hit(loss,min([shared]+[values[k+h] for k in cross+same]))
                    if cross and same else None)
                res[key+'_vs_same'+h]=average(pools['same'],
                    lambda k:used[key]*hit(loss,min(shared,values[k+h])))
                res[key+'_vs_other'+h]=average(pools['other'],
                    lambda k:used[key]*hit(loss,min(shared,values[k+h])))
            res['paired_gain'+h]=res['local'+h]-res['paired'+h]
            res['pool_gain'+h]=res['local'+h]-res['pool'+h]
        assert res['paired_strict8']==int(ref['strict'])
        out.append(res)
    return out


def summary(rows,scope,device):
    # All fields are means over targets. Blank columns mean there are no
    # eligible controls. For conditional comparisons use a common subset.
    record=dict(scope=scope,group='',device=device,slot='',n=len(rows))
    for k in rows[0]:
        if k not in record:
            visible=[r[k] for r in rows if r[k] is not None]
            record[k]=float(np.mean(visible)) if len(visible)==len(rows) else None
    return record


def main(workers):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records=[r for group in pool.map(evaluate,range(16)) for r in group]
    assert len(records)==64
    for r in records:
        r['n']=1
    summaries=[]
    families=sorted(set(r['device'] for r in records))
    for name in ['ALL','excluding_Etalon']+families:
        origin=records if name=='ALL' else [r for r in records if (
            r['device']!='Etalon' if name=='excluding_Etalon' else r['device']==name)]
        for tag,rows in [('all',origin),('approved',[r for r in origin if r['approved']]),
                         ('paired_same_cross',[r for r in origin if r['approved'] and r['same_n'] and r['cross_n']]),
                         ('same_available',[r for r in origin if r['same_n']]),
                         ('cycle_present',[r for r in origin if r['cycle_available']]),
                         ('both_present',[r for r in origin if r['approved'] and r['cycle_available']])]:
            if rows:
                summaries.append(summary(rows,tag,name))
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    write(OUTPUT,records+summaries)
    for r in summaries:
        if r['scope'] in ('all','paired_same_cross','approved'):
            print(r['device'],r['scope'],r['n'],*(f"{k}={round(r[k],5)}" for k in
            ('local8','paired8','pool8','cycle8','cross8','other8','same8','paired_gain8',
             'pool_gain8','paired_use','pool_use','pool_exact','pool_strict8') if r[k] is not None))
    print("8 and 32 step controls match. Group library also checked in reverse order.")


if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 6)
