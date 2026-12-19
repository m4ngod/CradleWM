"""Follow-up on a failure of the frozen stage-ten learner."""
from pathlib import Path
import sys,os,csv,json,time,hashlib
HERE=Path(__file__).resolve().parent
H=HERE.parent
sys.path.insert(0,str(H))
for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(HERE/'private')
from runtime import expose,duel,boot,ci,np,write,ProcessPoolExecutor
import model,projection,echo
from challenge import worlds
from study import check as check_parent

def stamp():
    check_parent()
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [*(HERE/k for k in ('projection.py','run.py','echo.py','protocol.md')),H/'locked.json']}
def check():
    assert __debug__ and stamp()==json.loads((HERE/'freeze.json').read_text())['files']
def case(g,d):
    pool,measure,rx,read,ids,done=expose(d,48)
    values=[];saved={}
    def observed(i):
        y=measure(i);values.append(y)
        return y
    def held():
        assert not saved and len(values)==48 and not done
        candidates=projection.learn(pool[ids],np.array(values))
        pending={k:f(rx) for k,f in candidates.items()}
        saved.update(candidates=candidates,pending=pending)
        saved['held']=read()
        return saved['held']
    pred,meta=model.learn(pool,observed,rx,held)
    assert done and ids==meta['ids']
    # Exactly the same stage ten choice as model.run; the callback above is the only change.
    incumbent=pred['grow'];base=incumbent(rx)
    arms={k:(pred[k],meta['used'].get(k,0)) for k in ('grow','gp','gp_raw','v9')}
    for k,f in saved['candidates'].items():
        accepted=duel(saved['pending'][k],base,saved['held'])
        assert np.array_equal(saved['pending'][k],f(rx))
        ok=meta['trigger'] and accepted
        arms[k]=(f if ok else incumbent,int(ok))
        if k=='update':
            arms['always_search']=(f if accepted else incumbent,int(accepted))
            arms['raw']=(f,0)
    x=d['x'][208:];y=d['y'][208:]
    metrics={}
    for k,(f,used) in arms.items():
        e=f(x)-y
        assert e.shape==(304,) and np.isfinite(e).all()
        metrics[k]=dict(mae=float(abs(e[:256]).mean()),shift=float(abs(e[256:]).mean()),accept=int(used),
            recovery=int(np.linalg.norm(e[:256])<=.20*np.linalg.norm(y[:256])) if np.any(y) else -1)
    for k,M in metrics.items():
        M['better']=int(M['mae']<metrics['grow']['mae']-1.e-9)
        M['worse']=int(M['mae']>metrics['grow']['mae']+1.e-9)
    audit={}
    if d['name'] in ('rotor','echo'):
        a,t=echo.reference(g,d['name'])
        for k,m in saved['candidates'].items():
            audit[k]=dict(channel=int(m.axis==a),cosine=float(abs(m.time@t)) if m.axis==a else 0.,
                          axis=m.axis,direction=m.time.tolist())
    return dict(group=g,law=d['name'],alarm=meta['trigger'],ids=ids,arms=metrics,audit=audit)
def group(g):
    check()
    return [case(g,d) for d in [*worlds.make(g),echo.make(g)[0]]]
def dump(name,rows):
    with (HERE/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def aggregate():
    check()
    D=[r for g in range(100,132) for r in json.loads((HERE/'private'/f'{g}.json').read_text())]
    means=[];pairs=[];fits=[];B=boot(32,5129072)
    for law in dict.fromkeys(r['law'] for r in D):
        cases=[r for r in D if r['law']==law]
        assert [r['group'] for r in cases]==list(range(100,132))
        M={}
        for k in cases[0]['arms']:
            V={a:np.array([r['arms'][k][a] for r in cases]) for a in cases[0]['arms'][k]}
            M[k]=V['mae'];mu,l,h=ci(B,M[k])
            means.append(dict(law=law,arm=k,n=len(cases),mae=mu,lo=l,hi=h,shift=round(float(V['shift'].mean()),8),
                  alarm=sum(r['alarm'] for r in cases),accept=sum(V['accept']),better=sum(V['better']),worse=sum(V['worse']),
                  recovery=sum(V['recovery']) if law!='stable' else ''))
        for k in ('grow','fixed','gp','gp_raw','v9','always_search'):
            correction=6 if law in ('rotor','echo') and k in ('grow','fixed','gp') else 1
            delta=M['update']-M[k]
            mu,l,h=ci(B,delta,correction)
            pairs.append(dict(law=law,reference=k,correction=correction,difference=mu,lo=l,hi=h,
                              wins=sum(delta<-1.e-9),losses=sum(delta>1.e-9)))
            if correction>1:print(law,k,mu,l,h)
        for k in cases[0]['audit']:
            C=np.array([r['audit'][k]['cosine'] for r in cases])
            fits.append(dict(law=law,proposal=k,n=len(C),right_channel=sum(r['audit'][k]['channel'] for r in cases),
                         mean_cosine=round(float(C.mean()),9),median_cosine=round(float(np.median(C)),9),
                         cosine_gt_099=sum(C>.99)))
    dump('summary.csv',means);dump('paired.csv',pairs);dump('directions.csv',fits)
if __name__=='__main__':
    if sys.argv[1]=='lock':
        with open(HERE/'freeze.json','x') as f:json.dump(dict(files=stamp(),time=time.time()),f,indent=2)
    elif sys.argv[1]=='run':
        check();(HERE/'private').mkdir(exist_ok=True)
        t=time.time()
        with ProcessPoolExecutor(5) as workers:
            for g,r in zip(range(100,132),workers.map(group,range(100,132))):
                write(HERE/'private'/f'{g}.json',r)
                if not (g-99)%4:print('Completed',g-99,round(time.time()-t,2),flush=True)
        aggregate()
    else:aggregate()
