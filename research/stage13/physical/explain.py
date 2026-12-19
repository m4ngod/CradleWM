"""Post-score diagnostics only. No changes to any model or score."""
from .audit import *
from .adaptive import states
def crossings():
    records=json.loads((P/'follow_catalog.json').read_text())
    summaries=[]
    for obj in records:
        if obj['family']!='spring':continue
        i=obj['group'];rec=obj['record']
        p=rec['pool'][rec['selected']]
        assert p['kind']=='linear'
        fn=device('spring',i)
        # The hidden state is not queried. Recover the externally observable
        # eighth-reading impulse coefficients from seven independent pulses.
        eye=np.zeros((7,9));eye[:,:7]=np.eye(7)
        row=fn(eye)[:,7]
        rng=np.random.default_rng([131299,i])
        U=rng.normal(size=(128,7))
        U-=np.outer(U@row,row)/(row@row)
        U*=3./np.max(abs(U),axis=1,keepdims=True)
        Z=np.zeros((256,9));Z[:128,:7]=U;Z[128:,:7]=-U
        true=fn(Z)
        gap=lambda v:v[:128]-v[128:]
        near(gap(true[:,7]),np.zeros(128))
        X=Z[:,:8]
        now=evaluate(p,X);future=evaluate(p,Z)
        # Remove the part of the learned vector invisible to its instantaneous
        # readout. This leaves the eighth prediction unchanged exactly.
        a=np.array(p['feedback']);w=np.array(p['readout'][:-1]);c=p['readout'][-1]
        memories=states(X,a)[:,:-1]
        visible=np.outer(memories@w,w)/(w@w)
        near(visible@w+c,now)
        def forward(z):return np.column_stack((z@a,z[:,:-1]))@w+c
        near(forward(memories),future)
        projected=forward(visible)
        prior=replay(rec['old'],Z)[:,-1]
        kernel=controls.kernel(*batch('spring',i))(Z)
        err=lambda pred:float(abs(pred-true[:,-1]).mean())
        mag=lambda v:float(np.mean(abs(gap(v))))
        summaries.append(dict(group=i,order=p['order'],position_gap=mag(true[:,7]),
                    forecast_position_gap=mag(now),next_gap=mag(true[:,-1]),
                    forecast_gap=mag(future),projection_gap=mag(projected),
                    maefull=err(future),maeprojected=err(projected),maeold=err(prior),maekernel=err(kernel)))
    csvout('crossings',summaries)
    print('Equal-position probe',len(summaries),'groups',
        {k:round(np.mean([r[k] for r in summaries]).item(),5) for k in list(summaries[0])[2:]})
def aggregates():
    table=read('follow_scores')
    summaries=[]
    for f in CATEGORIES:
        rows=[r for r in table if r['family']==f]
        summary=dict(family=f,groups=len(rows))
        for j in range(5):summary['n'+str(j)]=sum(int(r['order'])==j for r in rows)
        for k in list(rows[0])[4:]:summary[k]=float(np.mean([float(r[k]) for r in rows]))
        summaries.append(summary)
    csvout('follow_means',summaries)
    seq=[]
    for n in ('primary','bonus'):
        v=read(n+'_steps')
        bank=json.loads((P/(n+'.json')).read_text())
        for fam,records in bank.items():
            rows=[r for r in v if r['family']==fam]
            total=lambda k:sum(int(r[k]) for r in rows)
            seq.append(dict(family=fam,memory=sum(r['memory'] for r in records),
                hold=total('hold'),hold_ok=total('hold_ok'),move=total('updates'),move_ok=total('update_ok'),
                ambiguous=total('ambiguous'),
                hold_rate=total('hold_ok')/total('hold') if total('hold') else '',
                move_rate=total('update_ok')/total('updates') if total('updates') else ''))
    csvout('transition_means',seq)
    decisions=read('follow_challenge')
    rows=[]
    for k in ('base','passive','active'):
        for kind in ('delay','normal','pulse'):
            t=[r for r in decisions if r['method']==k and r['probe']==kind]
            rows.append(dict(method=k,probe=kind,n=len(t),changes=sum(int(r['changes']) for r in t),
                        mae=np.mean([float(r['mae']) for r in t]).item()))
    csvout('challenge_means',rows)
if __name__=='__main__':
    check(True);aggregates();crossings()

