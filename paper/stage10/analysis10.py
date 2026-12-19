from runtime import np,dump,ci,boot
def analyze(data):
    B=boot(32,39185);means=[];pairs=[];audit=[]
    for role in ('source','target','altered','challenge','control'):
        rows=[r for r in data if r['role']==role]
        laws=list(dict.fromkeys(r['law'] for r in rows))
        for law in (['all'] if role!='control' else [])+laws:
            S=[r for r in rows if r['j']<4 and law=='all' or r['law']==law]
            values={};meta={}
            for r in S:
                arms={a['arm']:a for a in r['results']}
                for k,a in arms.items():
                    arm=k+str(r['cost'])
                    ref=arms['grow' if k in ('memory','miswired') else 'v9']
                    improves=a['mae']<ref['mae']-1e-9
                    worse=a['mae']>ref['mae']+1e-9
                    for metric,v in {**a,'improves':int(improves),'worse':int(worse),'alarm':r['meta']['trigger']}.items():
                        if metric=='arm' or (metric=='recovery' and v<0):continue
                        values.setdefault((arm,metric),[]).append(v)
            stats={}
            for (arm,metric),v in values.items():
                a=np.asarray(v).reshape(32,-1)
                stats[arm,metric]=a
                mu,l,h=ci(B,a.mean(1))
                means.append(dict(role=role,law=law,arm=arm,metric=metric,n=len(v),mean=mu,low=l,high=h))
            comparisons=[('grow64',k+'64') for k in ('v9','readout','fixed','gp','gp_raw','force')]
            if ('memory40','mae') in stats:
                comparisons+=[('memory40',k) for k in ('grow40','miswired40','grow64','v964','gp40','gp64')]
            for k,ref in comparisons:
                for metric in ('mae','shift','recovery'):
                    if (k,metric) not in stats:continue
                    v=stats[k,metric]-stats[ref,metric]
                    m=1
                    if law=='all' and metric=='mae':
                        if role in ('source','target','challenge') and k=='grow64' and ref in ('v964','readout64','fixed64','gp64'):m=12
                        if role=='target' and k=='memory40' and ref in ('grow40','miswired40','grow64'):m=3
                    mu,l,h=ci(B,v.mean(1),m)
                    pairs.append(dict(role=role,law=law,arm=k,ref=ref,metric=metric,correction=m,delta=mu,low=l,high=h,
                        wins=int((v<-1e-9).sum()),losses=int((v>1e-9).sum())))
                    if m>1:print(role,k,ref,mu,l,h)
    dump('results.csv',means);dump('pairs.csv',pairs)
    from bridge.worlds import curves
    from growth import Curve
    u=np.linspace(-1.,1.,2001)
    for r in data:
        if 'curve' not in r:continue
        ref=np.asarray(curves(r['group'],u))[r['j']]
        z=Curve(**r['curve'])(u)
        corr=float(abs(np.corrcoef(ref,z)[0,1]))
        audit.append(dict(group=r['group'],law=r['law'],site=r['meta']['site'][0],axis=r['lift'],absolute_correlation=corr))
    if audit:dump('shapes.csv',audit)
    dump('portability.csv',[dict(role=role,**{k:sum(r.get(k,0) for r in data if r['role']==role and r['cost']==40)
                                      for k in ('available','matched')}) for role in ('target','altered')])
if __name__=='__main__':
    from study import check,read
    check();analyze(read())
