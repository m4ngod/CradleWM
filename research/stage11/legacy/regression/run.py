"""Regression against the exact remix objects studied in stage nine."""
from pathlib import Path
import csv, json, sys, os, hashlib
HERE = Path(__file__).resolve().parent
os.environ.update({k:str(HERE/'private') for k in ('TEMP','TMP','TMPDIR')})
sys.path.insert(0, str(HERE.parent))
from runtime import np, write, boot, ci, memory9, expose, acquire, old, diagnose
from runtime import discover, expand, submit, duel, ProcessPoolExecutor
from study import check
from model import run, scores
from remix.worlds import make

ARMS = ('v9','grow','fixed','gp','gp_raw','readout','force')
LAWS = ('coupling','mismatch','cubic_drive','slip','stable')


def signature():
    files = ['run.py','PLAN.md','prior.csv','remix/lock.json','../locked.json']
    files += ['remix/'+s for s in json.loads((HERE/'remix/lock.json').read_text())]
    return {s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in files}


def verify():
    check()
    h = signature()
    assert h == json.loads((HERE/'lock.json').read_text())['hashes']
    for s,v in json.loads((HERE/'remix/lock.json').read_text()).items():
        assert h['remix/'+s] == v
    assert h['prior.csv']=='b1fc957b424bfeb4cc7828bfd244ae86109a0b5c54a6371855ad4530a9b75139'
    assert h['remix/lock.json']=='c702795511b3abf8c6624a9624f6575952605ce464523dc92240e83723eef34a'


def replay(d,meta,prediction):
    # Independent reconstruction of the stage-nine compose branch. Uses exactly
    # the same simulated readings. No additional observations enter model.run.
    pool,measure,rx,read,seen,done=expose(d,48)
    ids,y=acquire(pool,measure,48)
    assert list(ids)==seen==meta['ids']
    X=pool[ids]
    initial=old(pool,ids,y)
    alarm,_,res,_=diagnose(pool,ids,y)
    extra={}
    if alarm:
        extra['expr']=discover(X,y,res,initial.q)[0]
        proposal,names,_=expand(X,y,memory9())
        q=proposal(rx)
    received=[]
    def review():
        received.append(read())
        return received[0]
    chosen,_=submit(initial.candidates,extra,rx,review)
    assert done==[True]
    expr=chosen.get('expr',chosen['v8'])[0]
    ok=bool(alarm and duel(q,expr(rx),received[0]))
    baseline=proposal if ok else expr
    x=d['x'][208:]
    assert np.allclose(baseline(x),prediction(x),rtol=0,atol=1.e-10)
    return dict(alarm=int(alarm),accepted=int(ok),
                edited=int(ok and any(t[0]!='base' for t in names)),
                expr=float(abs(expr(x[:256])-d['y'][208:464]).mean()))


def execute(g):
    verify()
    cases=make(g)
    assert tuple(d['name'] for d in cases)==LAWS
    rows=[]
    for d in cases:
        predictions,meta=run(d)
        assert len(meta['ids'])==len(set(meta['ids']))==48
        oldmeta=replay(d,meta,predictions['v9'])
        measurements={v['arm']:v for v in scores(d,predictions,meta)}
        assert set(measurements)==set(ARMS)
        for arm,v in measurements.items():
            baseline=oldmeta['expr'] if arm=='v9' else measurements['v9']['mae']
            delta=v['mae']-baseline
            if arm=='v9':
                v.update({k:oldmeta[k] for k in ('alarm','accepted','edited')})
            elif arm=='gp_raw':
                v['accepted']=None
            else:
                v['alarm']=meta['trigger'] if arm not in ('force','gp') else None
            v.update(benefit=int(delta < -1.e-9),harm=int(delta > 1.e-9))
        rows.append(dict(group=g,law=d['name'],ids=meta['ids'],metrics=measurements))
    return rows


def output(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report():
    verify()
    D=[r for g in range(32) for r in json.loads((HERE/'private'/f'group_{g}.json').read_text())]
    B=boot(32,1531009)
    summary=[];pairs=[];match=[]
    with (HERE/'prior.csv').open(encoding='utf8') as f:
        previous={(r['law'],r['metric']):r for r in csv.DictReader(f) if r['arm']=='compose'}
    for law in ('all',*LAWS):
        S=[r for r in D if (r['law']!='stable' if law=='all' else r['law']==law)]
        assert [r['group'] for r in S]==list(np.repeat(np.arange(32),4 if law=='all' else 1))
        vals={}
        for arm in ARMS:
            v=[r['metrics'][arm] for r in S]
            def array(metric):
                return np.array([a[metric] for a in v]).reshape(32,-1)
            for metric in ('mae','shift','recovery'):
                vals[arm,metric]=array(metric)
            mae,lo,hi=ci(B,vals[arm,'mae'].mean(1))
            n=lambda k:int(array(k).sum()) if v[0].get(k) is not None else ''
            summary.append(dict(law=law,arm=arm,n_cases=len(S),mae=mae,low=lo,high=hi,
                shift=round(float(vals[arm,'shift'].mean()),9),
                recovered=n('recovery') if law!='stable' else '',
                alarm=n('alarm'),adopted=n('accepted'),better=n('benefit'),worse=n('harm'),
                reference='expr' if arm=='v9' else 'v9'))
            if arm=='v9':
                for key in ('mae','shift','recovery','alarm','accepted','benefit','harm','edited'):
                    if key=='recovery' and law=='stable':continue
                    prior=previous[law,key]
                    assert int(prior['n'])==len(S)
                    a=array(key).mean(1)
                    lo0,hi0=np.quantile(B@a,[.025,.975])
                    Z=[round(float(vv),8) for vv in (a.mean(),lo0,hi0)]
                    old_values=[float(prior[k]) for k in ('mean','low','high')]
                    match.append(dict(law=law,metric=key,old_mean=old_values[0],current_mean=Z[0],
                                      low=Z[1],high=Z[2],match=int(old_values==Z)))
        for arm,ref in [('grow',a) for a in ARMS if a!='grow']+[(a,'v9') for a in ARMS if a not in ('grow','v9')]:
            for key in ('mae','shift','recovery'):
                if law=='stable' and key=='recovery':continue
                v=vals[arm,key]-vals[ref,key]
                m=6 if (arm=='grow' and ref in ('v9','gp') and key=='mae'
                        and law in ('all','cubic_drive','slip')) else 1
                mu,l,h=ci(B,v.mean(1),m)
                gain=v if key=='recovery' else -v
                pairs.append(dict(law=law,arm=arm,ref=ref,metric=key,correction=m,
                    delta=mu,low=l,high=h,wins=int((gain>1.e-9).sum()),losses=int((gain< -1.e-9).sum())))
                if m>1:print(law,arm,ref,mu,l,h)
    output('summary.csv',summary)
    output('pairs.csv',pairs)
    output('verification.csv',match)
    assert len(match)==len(previous) and all(v['match'] for v in match)
    print('Stage-nine matching rows:',len(match))


if __name__=='__main__':
    if sys.argv[1]=='lock':
        check()
        with (HERE/'lock.json').open('x',encoding='utf8') as f:
            json.dump({'hashes':signature()},f,indent=2)
    elif sys.argv[1]=='run':
        verify()
        (HERE/'private').mkdir(exist_ok=True)
        with ProcessPoolExecutor(4) as workers:
            for g,result in enumerate(workers.map(execute,range(32))):
                write(HERE/'private'/f'group_{g}.json',result)
                if g%4==3:print('Finished',g+1,flush=True)
        report()
    elif sys.argv[1]=='aggregate':
        report()
    else:
        raise ValueError('Expected run or aggregate')
