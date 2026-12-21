"""Paired conditional inference, stratified by simulator family."""
from attribution import *
TESTS=[(1,'cwm8','single8'),(1,'cwm8','rewire8'),(1,'single8','stage198'),
       (1,'cwm32','single32'),(0,'cwm8','single8')]
def assess(out):
    rows=read(out/'new_scores.csv')
    assert len(rows)==480
    samples=sd(216873).integers(0,16,(50000,3,16))+16*np.arange(3)[None,:,None]
    tests=[]
    for mix,a,b in TESTS:
        def agg(k):
            def inside(s):
                r=[x for x in rows if x['stream']==s and int(x['mix'])==mix]
                assert len(r)==(4 if mix else 6)
                return mean(float(x[k]) for x in r)
            return np.array([inside(c+str(i)) for c in 'ijk' for i in range(16)])
        x,y=agg(a),agg(b)
        d=x-y
        lo,hi=np.quantile(d[samples].mean((1,2)),[.005,.995])
        fam=d.reshape(3,16).mean(1)
        tests.append(dict(mixed=mix,method=a,base=b,err=x.mean(),ref=y.mean(),diff=d.mean(),
                          pct=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,i=fam[0],j=fam[1],k=fam[2],
                          win=sum(d<-1e-10),tie=sum(abs(d)<=1e-10),loss=sum(d>1e-10),
                          pass_test=int(hi<0 and max(fam)<0 if mix else hi<.025)))
    write(out/'contrasts.csv',tests)
    summary=[]
    for panel in ('all','i','j','k'):
        for rep in ('all','three','replica'):
            r=[x for x in rows if panel in ('all',x['panel']) and rep in ('all',x['condition'])]
            v=[x for x in r if int(x['mix'])]
            n=[x for x in r if not int(x['mix'])]
            means={a:mean(float(x[a]) for x in v) for a in ('stage198','single8','rewire8','cwm8','single32','cwm32','ideal8','linked8','receiver8','linear8','sysid8','cold8')}
            ids=lambda c:{(x['stream'],x['role']) for x in v if int(x['strict']) and x['condition']==c}
            summary.append(dict(panel=panel,rep=rep,mixed=len(v),other=len(n),**means,
                                used=sum(int(x['used']) for x in v),correct=sum(int(x['correct']) for x in v),
                                strict=sum(int(x['strict']) for x in v),strict_bridge=sum(int(x['strict_bridge']) for x in v),
                                strict_twice=len(ids('three')&ids('replica')) if rep=='all' else '',
                                off=sum(int(x['used']) for x in n),
                                pair_pct=100*(1-means['cwm8']/means['single8']),
                                bridge_pct=100*(1-means['cwm8']/means['rewire8'])))
    write(out/'by_family.csv',summary)
    print((out/'contrasts.csv').read_text('utf8'))
    print((out/'by_family.csv').read_text('utf8'))
if __name__=='__main__':assess(D/'results')
