"""Post hoc paired replay. No outcome, policy, or history is written back.

One question uses only the first paid trace of every encounter and all past
snapshots to test the frozen entry gate. A second diagnostic uses the true A/B
source identities to test an ideal retrieval followed by the frozen swap.
These diagnostics have more information than the five-slot online learner.
They are outside the twelve primary comparisons.
"""
from score19 import *


def gate(case, rows, lex):
    if precheck(rows, case.u, case.y) != 'match':
        return -1
    q=select(case.menu(rows,lex,True))
    assert q.action=='keep' and q.m.key()==next(
        digest(r['model']) for r in rows if r['id']==q.src[0])
    return int(q.src[0])


def diagnose(sid):
    c,g=sid[0],int(sid[1])
    folder=P/'evidence'/'new'/'active'/sid
    log=lines(folder/'log.jsonl')
    snapshots=lines(folder/'memory.jsonl')
    frozen=[r for r in read(P/'results'/'new'/'scores.csv')
            if r['policy']=='active' and r['stream']==sid]
    archive={}
    decisions=[]
    with np.load(folder/'obs.npz', allow_pickle=False) as z:
        for k,d in enumerate(log):
            prev=snapshots[k-1] if k else Agent().record()
            assert digest(prev)==d['before']
            current={r['id']:r for r in prev['rows']}
            assert current.keys() <= archive.keys()
            for i,r in current.items():
                assert r['model']==archive[i]['model'] and r['carrier']==archive[i]['carrier']
            r,u,y=[z[str(k)+x] for x in 'ruy']
            case=Case(r,u[:1],y[:1])
            base=gate(case,prev['rows'],prev['lex'])
            assert (base>=0)==(d['n']==1)
            if base>=0:
                assert d['decision']['src']==[base]
            # Only prior, actually stored records are accessible. No role
            # information is used to decide whether or what to recover.
            full=gate(case,list(archive.values()),prev['lex'])
            decisions.append((base,full,set(current),len(archive)))
            for t in snapshots[k]['rows']:
                if t['id']==k:
                    assert k not in archive
                    archive[k]=t

    # Separate offline evaluation. No access to later records in any probe.
    out=[]
    seq=stream(c,g)
    with np.load(folder/'obs.npz', allow_pickle=False) as z:
        for k,((role,dev),(base,full,ids,count)) in enumerate(zip(seq,decisions)):
            d=log[k]
            f=frozen[k]
            assert role==f['role'] and int(f['visit'])==k
            row=dict(stream=sid,visit=k,role=role,live_n=len(ids),archive_n=count,
                     has_A=int(0 in ids),has_B=int(1 in ids),live_hit=base,
                     archive_hit=full,original_traces=d['n'],expected=(g%2 if role=='return' else -1))
            out.append(row)
            if role not in ('return','cross','state'):
                continue
            r,u,y=[z[str(k)+x] for x in 'ruy']
            case=Case(r,u,y)
            cold=select(case.new+case.novel).m
            assert cold.key()==d['selected']['cold']['key']
            models=dict(chosen=Box.load(d['model']),cold=cold)
            if role=='return':
                true_source=g%2
                row['present']=int(true_source in ids)
                if full>=0:
                    assert full<k
                    models['recovered']=Box.load(archive[full]['model'])
            elif role=='cross':
                assert 1<k and set((0,1))<=archive.keys()
                q=case.swap(archive[0],archive[1])
                assert q.src==(0,1)
                models['swap']=q.m
                row['present']=int({0,1}<=ids)
                assert row['present']==int(f['available'])
                if row['present']:
                    assert info(q) in d['options']
            else:
                models['unchanged']=Box.load(log[0]['model'])
                row['located']=int(f['located'])
            for h in (8,32):
                main=test(c,g,k,h)
                truth=dev(main)
                for a,b in (('chosen','cwm'),('cold','cold')):
                    e=deviation(models[a].rollout(main)[:,-1],truth)
                    assert abs(e-float(f[b+str(h)]))<1e-9
                if h==8 and role=='cross' and row['present']:
                    assert abs(deviation(q.m.rollout(main)[:,-1],truth)-float(f['right_err']))<1e-9
                probes=np.random.default_rng([*seeds(c,g,k),1907113,h]).uniform(-1,1,(4096,h,2))
                target=dev(probes)
                for label,m in models.items():
                    row[label+str(h)]=deviation(m.rollout(probes)[:,-1],target)
    return out


def summarize(rows):
    assert len(rows)==352 and len({(r['stream'],r['visit']) for r in rows})==352
    rets=[r for r in rows if r['role']=='return']
    other=[r for r in rows if r['role']!='return']
    for field in ('live_hit','archive_hit'):
        print(field,'exact returns',sum(r[field]==r['expected'] for r in rets),len(rets),
              'false hits',sum(r[field]>=0 for r in other),len(other))
    for role,groups,alt in [('return',('present',0),'recovered'),
                             ('cross',('present',0),'swap'),
                             ('state',('located',1),'unchanged')]:
        subset=[r for r in rows if r['role']==role]
        assert len(subset)==32
        for label,selected in [('all',subset),('subset',[r for r in subset if r[groups[0]]==groups[1]])]:
            print(role,label,len(selected),'original traces',sum(r['original_traces'] for r in selected))
            for h in ('8','32'):
                v=[r for r in selected if alt+h in r]
                if not v:continue
                print(h,'mean', {a:round(mean(t[a+h] for t in v),6) for a in ('chosen','cold',alt)},
                      'chosen beats cold',sum(t['chosen'+h]<t['cold'+h] for t in v),
                      'alternative beats cold',sum(t[alt+h]<t['cold'+h] for t in v),
                      'alternative beats chosen',sum(t[alt+h]<t['chosen'+h] for t in v))


if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[r for block in pool.map(diagnose,[c+str(i) for c in 'abcd' for i in range(8)])
              for r in block]
    summarize(rows)
    target=P/'results'/'diagnostic.csv'
    if not target.exists():
        write(target,rows)
    else:
        reference=read(target)
        assert len(reference)==len(rows)
        for a,b in zip(reference,rows):
            for key,v in a.items():
                if str(b.get(key,''))!=v:
                    assert abs(float(b[key])-float(v))<1e-9
        print('PASS diagnostic replay')
