"""Post-hoc readout-only refit, preserving exactly selected operations and original actions.
A separate calibration reads the positive control's latent variable after all outcomes are sealed."""
from positive import suite,equation,CODES
from gradeb import *
def diagnose(job):
    root,c,g,rep=job
    sid=c+str(g)
    path=root/(sid+'_'+str(rep))
    logs=[json.loads(s) for s in (path/'log.jsonl').read_text('utf8').splitlines()]
    rows=[]
    sequence0=suite if c in CODES else sequence
    with np.load(path/'paid.npz') as db, np.load(path/'pred.npz') as orig:
        for k,(role,device) in enumerate(sequence0(c,g)):
            if role not in ('C','R','N'):continue
            paid={n[2:]:db[n] for n in db.files if n.startswith(str(k)+'_')}
            r,u,y=[paid[n] for n in 'ruy']
            log=logs[k];d=log['selected'];name=d['name']
            assert key(paid)==log['paid']
            x=paid['pool'][log['trials']['main']['ids']]
            u1=np.concatenate([u,x]);y1=np.concatenate([y,paid['main']])
            test=probes(c,g,rep,k,8);truth=device(test)
            before=orig[str(k)+'_main8']
            row=dict(stream=sid,rep=rep,role=role,method=name,initial=mae(before,truth),refitted=mae(before,truth),
                previous=mae(orig[str(k)+'_stage218'],truth),changed=0)
            if d['op']:
                def refit(U,Y):
                    opts=instantiate(name.split('/')[0],d['op'],d['src'],r,U,Y)
                    return next(t.m for t in opts if t.name==name)
                a=refit(u,y);b=refit(u1,y1)
                np.testing.assert_allclose(a.rollout(test)[:,-1],before,rtol=1.e-10,atol=1.e-10)
                row.update(refitted=mae(b.rollout(test)[:,-1],truth),changed=1)
                if role=='C' and c in CODES and d['kind']=='bank':
                    x=np.random.default_rng([211529,ord(c),g,rep]).uniform(-1,1,(2048,8,2))
                    latent=equation(c,g)(x)
                    state=bank.features(d['op'][1],x)[:,-1,::3]
                    err=np.mean(abs(state-latent[:,None]),0)
                    node=d['op'][1][int(np.argmin(err))]
                    row.update(state_mae=min(err),op=node['op'],correct_op=int(node['op']==('toggle' if c=='p' else 'onset')))
            elif name in FIX:
                row.update(refitted=mae(orig[str(k)+'_full_'+name+'8'],truth),changed=1)
            elif name=='sysid':
                row.update(refitted=mae(orig[str(k)+'_sysfull8'],truth),changed=1)
            rows.append(row)
    return rows
def analyze():
    roots=[(P/'primary',PANELS),(P/'positives',CODES)]
    for root,codes in roots:assert manifest(root,codes)==json.loads((root/'forecasts.lock').read_text('utf8'))
    with ProcessPoolExecutor(8) as pool:data=[r for a in pool.map(diagnose,[j for root,codes in roots for j in jobs(root,codes)]) for r in a]
    save(P/'results/refit.csv',data)
    for codes in [PANELS,CODES]:
        for role in 'CRN':
            a=[r for r in data if r['stream'][0] in codes and r['role']==role]
            print(codes,role,len(a),sum(r['changed'] for r in a),*[round(mean(r[k] for r in a),6) for k in ['initial','refitted','previous']])
    for c in CODES:
        a=[r for r in data if r['stream'][0]==c and 'state_mae' in r]
        print(c,len(a),sum(r['correct_op'] for r in a),mean(r['state_mae'] for r in a) if a else None)
if __name__=='__main__':analyze()
