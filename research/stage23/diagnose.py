"""Post-hoc, evaluator-only decomposition. Truth never goes back into a learner."""
from score import *
from math import erfc,sqrt
def tail(t):return .5*erfc(t/sqrt(2.))
def audit(root):
    assert json.loads((root/'forecasts.lock').read_text('utf8'))==hashes(root)
    rows=[]
    for _,c,g,s in jobs(root):
        seq=sequence(c,g);pool=generate_pool([230104,ord(c),g,s,2])
        saved=info(root/(c+str(g)+'_'+str(s)))[2]['pair']
        def suffix(f):return measure(f,pool.reshape(128,8,2)).reshape(64,2,8,5)[:,:,-3:]
        a,b=suffix(seq[1][1]),suffix(seq[2][1])
        ca,cb=a[:,0]-a[:,1],b[:,0]-b[:,1]
        true=(cb-ca).reshape(64,-1)
        dist=np.linalg.norm(true,axis=1)
        optimal=tail(max(dist)/(.12*sqrt(2)))
        for mode in POLICIES:
            v=saved['c_'+mode];w=saved['d_'+mode];i=v['i']
            assert (i,v['a'],v['b'])==(w['i'],w['a'],w['b'])
            x,y=np.asarray(v['a']),np.asarray(v['b'])
            d=(y-x).reshape(-1);norm=np.linalg.norm(d)
            if norm<=1.e-12:
                err=.5;align=0.;mid=0.
            else:
                z0,z1=[decision(x,y,k[i]) for k in (a,b)]
                err=.5*(tail(-z0)+tail(z1))
                align=float(d@true[i]/(norm*max(dist[i],1.e-10)))
                mid=.5*(z0+z1)
            rows.append(dict(stream=c+str(g),panel=c,rep=s,policy=mode,id=i,
                predicted_rms=norm/sqrt(15),real_rms=dist[i]/sqrt(15),opt_rms=max(dist)/sqrt(15),
                same=int(dist[i]<1.e-9),cos=align,wrong_sign=int(align<0),bias=abs(mid),
                model_error=err,exact_model_error=tail(dist[i]/(.12*sqrt(2))),opt_error=optimal))
    out=[]
    for panel in [CODES,*CODES]:
        for mode in POLICIES:
            a=[r for r in rows if r['panel'] in panel and r['policy']==mode]
            v=dict(panel=panel,policy=mode,n=len(a))
            for k in list(a[0])[5:]:
                v[k]=(sum if k in ('wrong_sign','same') else mean)(r[k] for r in a)
            v['separated_cos']=mean(r['cos'] for r in a if not r['same'])
            out.append(v)
    save(P/'results/separation_rows.csv',rows);save(P/'results/separation.csv',out)
def diagnose():
    scores=read(P/'results/main/scores.csv')
    rows=[]
    for c in [CODES,*CODES]:
        for role in 'CRN':
            a=[q for q in scores if q['panel'] in c and q['role']==role]
            v=dict(panel=c,role=role,n=len(a))
            for k in ('main8','main32','stage228','blocked8','cold8','same8'):
                v[k]=mean(float(q[k]) for q in a)
            if role=='C':
                for k in ['eligible','possible','confirmed','created','fresh']:v[k]=sum(int(q[k]) for q in a)
                for k in ['prior','threshold','best_new','best23','expanded']:v[k]=mean(float(q[k]) for q in a)
                v['threshold_miss']=sum(float(q['best_new'])>float(q['threshold']) and q['eligible']=='1' for q in a)
            else:
                for k in ['from_c','borrow','can_correct','can_harm','active_correct','active_wrong','active_switch','foreign_strict']+(['original','strict'] if role=='R' else []):
                    v[k]=sum(int(q[k]) for q in a)
                v['no_rival']=sum(q['challenger']==q['who'] for q in a)
                for k in ['active_final','random_final','cover_final','oracle','foreign']:v[k]=mean(float(q[k]) for q in a)
                v['foreign_use']=sum(q['foreign_source']!='local' for q in a)
            rows.append(v)
    save(P/'results/conditions.csv',rows)
if __name__=='__main__':
    lock('study');audit(P/'runs');diagnose()
