"""Descriptive replay. Reproduces the magnetic example, policy diagnostics and ablations.
Run from anywhere with Python and NumPy. Reads only the frozen records and score files.
"""
from pathlib import Path
import os,sys,json,csv
P=Path(__file__).resolve().parents[1]
E=P/'../../research'/'stage24'
sys.path.insert(0,str(E))
from run24 import env,rng,paid,test,calibrate,g
import numpy as np

def table(name):
    with (E/'rescored'/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def difference(a):
    return a[0,-3:]-a[1,-3:]
def replay(file):
    d=json.loads(file.read_text(encoding='utf8'))
    seed=d['seed']
    c,j,l=chr(seed[0]),seed[1],seed[2]
    s=d['S']
    f=env(c,j)[0]
    u,y=paid(f,seed,0)
    p,q=[g.fit(s[key],u,y) for key in ('prior_spec','challenger')]
    pool=rng(seed,2).uniform(-1,1,(64,2,8,2))
    pool[:,1,-3:]=pool[:,0,-3:]
    out={}
    for label,k in g.select(p,q,pool,u).items():
        x=pool[k]
        clean,m=f(x)
        obs=clean+rng(seed,3).normal(0,.06,(2,8,5))
        a,b=p.rollout(x),q.rollout(x)
        r=s['policy'][label]
        assert r['index']==k
        for key,v in g.validate(p,q,x,obs).items():
            assert np.isclose(v,r[key])
        da,db,dy,dc=map(difference,[a,b,obs,clean])
        sep=np.linalg.norm(db-da)
        mu=((db-da)*(dc-(da+db)/2)).sum()/max(1.e-10,.06*np.sqrt(2)*sep)
        x2,y2=calibrate(seed),test(seed,0,8)
        out[label]=dict(c=c,j=j,l=l,**r,sep=sep,mu=mu,truth=np.linalg.norm(dc),p=da,q=db,o=dy,x=x,m=m,
            losses=[g.loss(a,obs),g.loss(b,obs)],old=s['prior_spec'],spec=s['challenger'])
        if file.stem=='c7_1' and label=='active':
            z=q.states(x2)[0][:,:,-1].reshape(-1)
            coef=np.linalg.lstsq(np.column_stack([z,z*0+1]),f(x2)[1].reshape(-1),rcond=None)[0]
            def match(t):return q.states(t)[0][:,:,-1]*coef[0]+coef[1]
            pred=match(y2)
            h=f(y2)[1]
            out[label].update(coef=coef,true=h,pred=pred,pair=match(x),r2=1.-np.mean((h-pred)**2)/np.var(h))
    return out

def build():
    return {p.stem:replay(p) for p in sorted((E/'forecasts').glob('*.json'))}
def describe(data):
    case=data['c7_1']['active']
    print('c7_1', {k:v for k,v in case.items() if k not in ('true','pred','record','p','q','o')})
    for tag in ['p','q','o']:
        print(tag,np.linalg.norm(case[tag],axis=1))
    print('History RMS error',*[np.sqrt(np.mean((case[t]-case['o'])**2)) for t in ['p','q']])
    assert len(data)==72 and np.isclose(np.linalg.norm(case['o'][-1]),1.7019,atol=.0001)
    scores=table('scores')
    diag=table('diagnosis')
    assert len(scores)==288
    for group in ['a','b','c','abc']:
        records=[r for k,r in data.items() if k[0] in group]
        print('SET',group)
        for p in ['active','random','cover']:
            print(p,'medians [Z,sep,mu,truth,loss gain] and counts [gain,z,written]',
                np.round([np.median([r[p][v] for r in records]) for v in ('z','sep','mu','truth','gain')],5),
                [sum(r[p][key]>h for r in records) for key,h in [('gain',.02),('z',1.645),('write',0)]])
        for p in ['random','cover']:
            print(p,'changes',[sum(r['active']['write']==a and r[p]['write']==b for r in records) for a,b in [(1,0),(0,1)]])
        for role in 'SRDX':
            sub=[v for v in scores if v['family'] in group and v['role']==role]
            fields=('active','before','blind','random','cover','clear','refit','cold','forced','jepa','comet','sysid')
            print(role,' '.join('%s %.5f'%(a,np.mean([float(v[a+'8']) for v in sub])) for a in fields if sub[0][a+'8']))
            print('counts',' '.join('%s %d'%(a,sum(int(v[a]) for v in sub)) for a in ['harm','correct','loop','strict','full','joint','joint_trace','reuse','discover','bound','recover','external'] if sub[0][a]))
            if role=='R':
                for name in ['random','cover','blind']:
                    d=np.array([float(v[name+'8'])-float(v['active8']) for v in sub])
                    print('R vs',name,'better, worse, same',sum(d>1e-10),sum(d< -1e-10),sum(abs(d)<=1e-10))
        dg=[v for v in diag if v['family'] in group]
        print('proposal',np.round([np.mean([float(v[x]) for v in dg]) for x in ('r2','within','graph','shuffled')],6))
    for role in 'SRDX':
        z=[r for r in scores if r['role']==role]
        print(role,'2 horizons',[[round(np.mean([float(r[a+str(h)]) for r in z]),6) for a in ('active','jepa','comet','sysid')] for h in [8,32]])
    for row in table('primary'):
        print(row['roles'],row['vs'],round(float(row['delta']),5),row['wins'])
if __name__=='__main__':describe(build())
