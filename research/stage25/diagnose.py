"""Descriptive post hoc destination decomposition on the prespecified mixed panel."""
import replicate as study
from replicate import np,P,N,REPS,json,r,mixed,scoreone
from pathlib import Path

def main():
    study.check()
    root=P/'private'/'fresh'
    log=json.loads((root/'sealed.lock').read_text('utf8'))
    jobs=r.jobs()[:24*N]
    for job in jobs:
        name=r.label(job)+'.npz'
        assert r.sha(root/name)==log[name]
    output=[]
    for i in range(24):
        batch=jobs[i*N:(i+1)*N]
        rows,policies=zip(*(scoreone(job) for job in batch))
        mask=np.array([mixed(job)=='R' for job in batch])
        tie=np.random.default_rng([250494,i]).random((N,REPS))
        scores={k:np.stack([v['mix'][k] for v in policies]) for k in policies[0]['mix']}
        p=np.array([v['M0'] for v in rows])[:,None]
        q=np.array([v['M1'] for v in rows])[:,None]
        gain=p-q
        def take(k):
            rank=np.lexsort((tie,scores[k]),axis=0)
            sub=np.zeros_like(tie)
            np.put_along_axis(sub,rank[-6:],1,axis=0)
            return sub
        res={}
        for method in ('active','random','cover','prior','legacy'):
            selected=take(method)
            res[method+'_harm']=((gain< -1e-12)*selected).mean()*2
            res[method+'_error']=(p-selected*gain).mean()
        for title,selected in [('quota',take('active')),('free',(scores['active']>0).astype(float))]:
            blind=selected.mean(0,keepdims=True)+np.zeros_like(selected)
            byrole=selected.copy()
            for key,m in [('R',mask),('X',~mask)]:
                byrole[m]=selected[m].mean(0)
                res[title+'_accept_'+key]=selected[m].mean()
            for key,gate in [('observed',selected),('blind',blind),('shuffle',byrole)]:
                res[title+'_'+key]=(p-gate*gain).mean()
            res[title+'_across']=res[title+'_blind']-res[title+'_shuffle']
            res[title+'_within']=res[title+'_shuffle']-res[title+'_observed']
            res[title+'_total']=res[title+'_blind']-res[title+'_observed']
        res['coin_harm']=(gain< -1e-12).mean()
        for k in ('coin','random','cover','prior','legacy'):
            res[k+'_minus_active_harm']=res[k+'_harm']-res['active_harm']
        output.append(res)
    ids=np.random.default_rng(250495).integers(0,8,(30000,3,8))
    means={}
    for key in output[0]:
        data=np.array([v[key] for v in output]).reshape(3,8)
        boot=data[np.arange(3)[None,:,None],ids].mean((1,2))
        means[key]=[data.mean(),*np.quantile(boot,[.025,.975])]
    ref=json.loads((P/'replication.json').read_text('utf8'))['means']['abc']
    for k,t in [('quota_blind','M_coin'),('quota_observed','M_active'),('free_observed','M_active_free')]:
        assert abs(means[k][0]-ref[t])<1e-12
    assert abs(means['active_harm'][0]-ref['M_active_harm']*2)<1e-12
    (P/'diagnosis.json').write_text(json.dumps(means,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':main()
