"""Internally sealed rotation group and new objects from previously opened classes."""
from integrated import *
from study import check
def sig():
    return digest(['locked.json','rewire.py','integrated.py','frontier.py','frontier.md','temporal/projection.py','temporal/echo.py',
        'regression/remix/worlds.py',*['rotation/'+n for n in ('worlds.py','METHODS.md','lock.json','selftest.py')]])
def validate():
    check();verify('frontier_lock.json',sig())
def trial(g,s,d):
    p,ask,rx,read,seen,done=expose(d,48)
    pred,state=learn(p,ask,rx,read,True)
    assert state['ids']==seen and done
    X=d['x'][208:];y=d['y'][208:]
    rows=[];cache={}
    for k in ('grow','v9','gp','gp_raw','no_space','no_time','grid','full'):
        f=pred[k]
        if id(f) not in cache:cache[id(f)]=f(X)
        e=cache[id(f)]-y
        assert len(e)==304 and np.isfinite(e).all()
        mae=float(abs(e[:256]).mean())
        if k=='grow':base=mae
        rows.append(dict(g=g,suite=s,law=d['name'],arm=k,mae=mae,shift=float(abs(e[256:]).mean()),
              recovery=int(np.linalg.norm(e[:256])<=.20*np.linalg.norm(y[:256])) if np.any(y) else -1,
              better=int(mae<base-1e-9),worse=int(mae>base+1e-9)))
    full=rows[-1]
    full.update(route=state['route'],alarm=state['trigger'],approved=int(state['adopt']['full']),q=state['axis'],
        site=state['spatial_site'],channel=state['temporal_axis'],t=state['temporal_weights'])
    if s=='rotation' and np.any(y):full['alignment']=float(abs(np.asarray(d['q'])@np.array(state['axis'])))
    return rows
def group(g):
    validate()
    from rotation import worlds as r
    from regression.remix import worlds as a
    from challenge import worlds as b
    from temporal.echo import make
    rows=[]
    for s,cases in [('rotation',r.make(g)),('remix',a.make(300+g)),('history',[*b.make(300+g),make(300+g)[0]])]:
        for d in cases:rows+=trial(g,s,d)
    return rows
def report():
    validate()
    D=[r for g in range(32) for r in json.loads((P/'private'/f'frontier_{g}.json').read_text())]
    B=boot(32,710041)
    means=[];pairs=[];audit=[]
    for suite in ('rotation','history','remix'):
        tab=[r for r in D if r['suite']==suite]
        for name in ['all',*dict.fromkeys(r['law'] for r in tab)]:
            rows=[r for r in tab if (r['law']!='stable' if name=='all' else r['law']==name)]
            values={}
            for arm in dict.fromkeys(r['arm'] for r in rows):
                r=[a for a in rows if a['arm']==arm]
                assert [a['g'] for a in r]==list(np.repeat(np.arange(32),len(r)//32))
                v=np.array([a['mae'] for a in r]).reshape(32,-1).mean(1)
                values[arm]=v
                mu,l,h=ci(B,v)
                means.append(dict(suite=suite,law=name,arm=arm,n=len(r),mae=mu,low=l,high=h,
                    shift=float(np.mean([a['shift'] for a in r])),recovery=sum(a['recovery'] for a in r) if name!='stable' else '',
                    better=sum(a['better'] for a in r),worse=sum(a['worse'] for a in r)))
                if arm=='full':
                    cos=[a['alignment'] for a in r if 'alignment' in a]
                    audit.append(dict(suite=suite,law=name,n=len(r),alarm=sum(a['alarm'] for a in r),
                        spatial=sum(a['route']=='spatial' and a['approved'] for a in r),
                        temporal=sum(a['route']=='temporal' and a['approved'] for a in r),
                        cosine=float(np.mean(cos)) if cos else '',axis99=sum(a>.99 for a in cos) if cos else ''))
            for k in values:
                if k=='full':continue
                principal=k in ['v9','grow','gp',{'rotation':'no_space','history':'no_time','remix':'no_space'}[suite]]
                m=12 if name=='all' and principal else 1
                mu,l,h=ci(B,values['full']-values[k],m)
                pairs.append(dict(suite=suite,law=name,reference=k,correction=m,delta=mu,low=l,high=h))
                if m==12:print(suite,k,mu,l,h)
    dump('frontier.csv',means);dump('frontier_pairs.csv',pairs);dump('routes.csv',audit)
if __name__=='__main__':
    if sys.argv[1]=='lock':
        assert sig()['rotation/worlds.py']=='345d28c99e4422b0ddf8d7e09f33ab04cf60013821167fd329b471e9033bc1db'
        freeze('frontier_lock.json',sig())
    elif sys.argv[1]=='run':
        validate();jobs=[g for g in range(32) if not (P/'private'/f'frontier_{g}.json').exists()]
        t=time.time()
        with ProcessPoolExecutor(10) as ex:
            for g,rows in zip(jobs,ex.map(group,jobs)):
                write(P/'private'/f'frontier_{g}.json',rows)
                if (g+1)%4==0:print(g+1,round(time.time()-t,2),flush=True)
        report()
    else:report()
