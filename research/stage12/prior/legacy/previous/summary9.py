import csv,json
from pathlib import Path
import numpy as np
P=Path(__file__).parent.resolve()
def save(name,rows):
    (P/'out').mkdir(exist_ok=True)
    with (P/'out'/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def boot(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),20000)/n
def ci(B,v,m=1):
    low,high=np.quantile(B@v,[.025/m,1-.025/m])
    return [round(float(z),8) for z in [v.mean(),low,high]]
def read(s):
    return [r for g in range(48) for r in json.loads((P/'private'/f'{s}_{g}.json').read_text())]
def summarize():
    B=boot(48,932651)
    means=[]; pairs=[]; alarms=[]; stats=[]
    for s in ('composition','sealed9'):
        data=read(s)
        for law in ('all',*dict.fromkeys(r['law'] for r in data)):
            R=[r for r in data if (r['law'] not in ('stable','linear') if law=='all' else r['law']==law)]
            n=len(R)
            assert [r['group'] for r in R]==list(np.repeat(np.arange(48),n//48))
            arms=[a['arm'] for a in R[0]['scores']]
            for r in R:
                byname={a['arm']:a for a in r['scores']}
                assert set(byname)==set(arms)
                r['scores']=[byname[k] for k in arms]
            scores={}
            for j,arm in enumerate(arms):
                for k in ('mae','shift','replace','better','harm','zero','recovery'):
                    if law=='stable' and k=='recovery':continue
                    v=np.array([r['scores'][j][k] for r in R]).reshape(48,-1).mean(1)
                    scores[arm,k]=v
                    mu,l,h=ci(B,v)
                    means.append(dict(suite=s,law=law,n=n,arm=arm,metric=k,mean=mu,low=l,high=h))
            for ref in arms:
                if ref=='grow':continue
                for k in ('mae','shift','recovery'):
                    if law=='stable' and k=='recovery':continue
                    m=10 if k=='mae' and law=='all' and ref in ('v8','shallow','scramble','direct','kernel') else 1
                    mu,l,h=ci(B,scores['grow',k]-scores[ref,k],m)
                    pairs.append(dict(suite=s,law=law,ref=ref,metric=k,correction=m,delta=mu,low=l,high=h))
                    if m==10:print(s,ref,mu,l,h)
            count=lambda f:sum(map(f,R))
            alarm=count(lambda r:r['info']['alarm'])
            replace=count(lambda r:r['scores'][arms.index('grow')]['replace'])
            saved=count(lambda r:not r['info']['alarm'] and r['scores'][arms.index('force')]['better'])
            timeop=count(lambda r:r['scores'][arms.index('grow')]['replace'] and r['info']['program']['type']=='time')
            alarms.append(dict(suite=s,law=law,n=n,alarm=alarm,accepted=replace,new_time=timeop,missed_gain=saved))
            if law not in ('linear','stable','all'):
                for r in R:
                    rec=r['scores'][arms.index('grow')]
                    if not rec['replace']:continue
                    a=r['info']['program']
                    stats.append(dict(suite=s,law=law,group=r['group'],term=' + '.join(a['formula']),kind=a['type'],
                        v8=r['scores'][0]['mae'],deployed=rec['mae'],shift=rec['shift']))
    save('means.csv',means);save('paired.csv',pairs);save('decisions.csv',alarms)
    # Public examples selected by pre-specified first accepted case, no labels or weights.
    examples=[]
    for law in dict.fromkeys(r['law'] for r in stats):
        examples.append(next(r for r in stats if r['law']==law))
    save('examples.csv',examples)
if __name__=='__main__':summarize()

