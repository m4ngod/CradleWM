from study9 import P,validate,write,seal,sys,json,hashlib,time,ProcessPoolExecutor,np
from summary9 import save,ci,boot
from engine import old,diagnose,acquire,discover,duel,submit,zero
from synthesis import LearnedPool,Fit
def stamp():
    return dict(base=seal(),extra={s:hashlib.sha256((P/s).read_bytes()).hexdigest() for s in ['reuse.py','reuse.md','summary9.py']})
def tuplify(v):
    if isinstance(v,list):return tuple(map(tuplify,v))
    return v
def decode(prog):
    p=prog['parts']
    if prog['type']=='time':
        return LearnedPool(tuplify(p['stream']),np.array(p['weights']),p['bias'])
    return Fit(list(tuplify(p['trees'])),np.array(p['coefs']),np.array(p['mean']),np.array(p['scale']),
               p['bias'],None if p['knots'] is None else np.array(p['knots']))
def readbank(g):
    D=json.loads((P/'private'/f'composition_{g}.json').read_text())
    return [decode(r['info']['program']) for r in D[:4] if next(s for s in r['scores'] if s['arm']=='grow')['replace']]
def recall(bank,x,y,shift=0):
    def matrix(A):return np.stack([f(np.roll(A,shift,axis=-1)) for f in bank])
    if not bank:return zero
    M=matrix(x);mu=M.mean(1)
    F=M-mu[:,None];norm=(F*F).sum(1)+.002;gain=(F@y)/norm
    hat=1/len(y)+F*F/norm[:,None]
    cv=np.mean(((y-y.mean()-gain[:,None]*F)/np.maximum(.01,1-hat))**2,axis=1)
    i=int(cv.argmin())
    return lambda A:y.mean()+gain[i]*(matrix(A)[i]-mu[i])
def observe(v,b,bank=None):
    x=v['x'];obs=v['y']+v['noise'];pool=x[:192]
    ids,y=acquire(pool,obs.__getitem__,b)
    assert len(ids)==len(set(ids))==b and max(ids)<192
    initial=old(pool,ids,y)
    need,_,res,_=diagnose(pool,ids,y)
    candidates={}
    if need:candidates['grow']=discover(pool[ids],y,res,initial.q)[0]
    targets={}
    if bank is not None:
        for name,shift in [('warm40',0),('wrong40',1)]:
            targets[name]=recall(bank,pool[ids],y,shift)
    rx=x[192:208];pred={k:f(rx) for k,f in targets.items()}
    chosen,_=submit(initial.candidates,candidates,rx,lambda:obs[192:208])
    cold=chosen.get('grow',chosen['v8'])[0]
    forecasts={'cold'+str(b+16):(cold,False)}
    for k,p in pred.items():
        win=duel(p,cold(rx),obs[192:208])
        forecasts[k]=(targets[k] if win else cold,win)
    return forecasts,ids
def group(g):
    validate();assert stamp()==json.loads((P/'reuse_lock.json').read_text())['hashes']
    from composition.worlds import make
    sources=readbank(g);R=[]
    for c in make(g)[:4]:
        for role in ('related','changed'):
            v=c[role];X=v['x'][208:464];Y=v['y'][208:464]
            short,ix=observe(v,24,sources)
            full,jx=observe(v,48)
            assert jx[:24]==ix
            for k,(f,accept) in (short|full).items():
                e=f(X)-Y
                R.append(dict(group=g,source=c['name'],role=role,arm=k,mae=float(abs(e).mean()),
                    recovered=int(np.linalg.norm(e)<=.20*np.linalg.norm(Y)),used=int(accept),bank=len(sources)))
    return R
def analyze():
    D=[r for g in range(48) for r in json.loads((P/'private'/f'reuse_{g}.json').read_text())]
    B=boot(48,938521);S=[];T=[]
    for role in ('related','changed'):
        data={}
        for arm in ('warm40','cold40','wrong40','cold64'):
            R=[r for r in D if r['role']==role and r['arm']==arm]
            for k in ('mae','recovered','used','bank'):
                v=np.array([r[k] for r in R]).reshape(48,4).mean(1)
                mu,l,h=ci(B,v)
                S.append(dict(role=role,arm=arm,metric=k,mean=mu,low=l,high=h))
                if k=='mae':data[arm]=v
            if arm!='warm40':
                n=3 if role=='related' else 1
                mu,l,h=ci(B,data['warm40']-data[arm],n)
                T.append(dict(role=role,reference=arm,correction=n,delta=mu,low=l,high=h))
                print(role,arm,mu,l,h)
    save('reuse.csv',S);save('reuse_pairs.csv',T)
if __name__=='__main__':
    if sys.argv[1]=='lock':
        with open(P/'reuse_lock.json','x') as f:json.dump(dict(hashes=stamp(),time=time.time()),f,indent=2)
    elif sys.argv[1]=='run':
        with ProcessPoolExecutor(10) as ex:
            for g,rows in enumerate(ex.map(group,range(48))):
                write(P/'private'/f'reuse_{g}.json',rows)
                if not g%8:print(g,flush=True)
        analyze()
    else:analyze()

