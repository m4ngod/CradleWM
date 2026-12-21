"""Retrospective Stage 22 diagnostics for Stage 23. Run python -B case23.py.
Only explicit --extract FOLDER reads the old 21B workspace. Default uses archived inputs.
Never imported by the new learner. All role-aware diagnostics are counterfactuals.
"""
from refit_agent import *
ARCH=P/'archive'/'case_inputs.json'

def extract(root):
    """Archive summaries, source programs and measurement hashes, no test outcomes as features."""
    def table(fn):
        return {(q['stream'],int(q['rep']),q['role']):q for q in read(root/'results'/fn) if q.get('probes','512')=='512' and q['role'] in 'CR'}
    full=table('full/scores.csv')
    short=table('short.csv')
    repl=table('replication.csv')
    locks={k:json.loads((root/k/'forecasts.lock').read_text('utf8')) for k in ['fullruns','short_runs','replication_runs']}
    def log(k,sid,s):
        name=sid+'_'+str(s)+'/log.jsonl'
        f=root/k/name
        assert sha(f)==locks[k][name]
        return [json.loads(z) for z in f.read_text('utf8').splitlines()]
    records=[]
    for c in 'ijklmn':
        assert sha(root/'worlds'/('panel_'+c+'.py'))==sha(P/'archive'/('panel_'+c+'.py'))
        for g in range(8):
            sid=c+str(g)
            for t in range(6 if c in 'mn' else 3):
                s=t%3
                long=t<3
                logs=log('fullruns' if long else 'replication_runs',sid,s)
                target=next(j for j in [3,4] if j==int(full[sid,s,'R']['k']))
                src=logs[1];a=logs[target]
                score=full if long else repl
                q=dict(sid=sid,t=t,src=score[sid,s,'C'],target=target,pair=src['proposed']['pair'],
                       source_op=src['op'] if src['created'] else None,src_fit=src['fit'],target_fit=a['fit'])
                if long:q.update(active=full[sid,s,'R'],ids=a['ids']['active'])
                if c in 'mn':
                    record=log('short_runs',sid,s) if long else logs
                    assert record[1]['op']==src['op']
                    q.update(short=(short if long else repl)[sid,s,'R'],short_fit=record[target]['fit'])
                records.append(q)
    with ARCH.open('x',encoding='utf8') as f:f.write(dump(records))

def devices(c,g):
    return importlib.import_module('archive.panel_'+c).make(g)
def data(q,src=False):
    c,i=q['sid'];g=int(i);s=q['t']%3;long=q['t']<3
    k=1 if src else q['target']
    seed=[211601 if long else 211701,ord(c),g,s,k]
    rng=np.random.default_rng(seed)
    fn=devices(c,g)[1 if src else 3]
    u=rng.uniform(-1,1,(12 if src else 3,8,2))
    r=fn(np.empty((4,0,2)))+rng.normal(0,.06,(4,5))
    def measure(x):return np.stack([fn(x[:,:j]) for j in range(1,9)],1)
    y=measure(u)+rng.normal(0,.06,(len(u),8,5))
    sets={'base':(u,y)}
    if src:assert key([r,u,y])==q['src_fit']
    elif 'short' in q:assert key([r,u,y])==q['short_fit']
    if long and not src:
        pool=rng.uniform(-1,1,(64,8,2));noise=rng.normal(0,.06,(3,8,5))
        for tag,ids in [('active',q['ids']),('uniform',[0,1,2])]:
            x=pool[ids]
            sets[tag]=(np.concatenate([u,x]),np.concatenate([y,measure(x)+noise]))
        assert key([r,*sets['active']])==q['target_fit']
    t=np.random.default_rng([211602 if long else 211702,ord(c),g,s,k,8]).uniform(-1,1,(512,8,2))
    return r,sets,t,fn(t)

def oracle(g,x):
    # Privileged true internal fabric state from the archived simulator.
    p,r=devices('m',g)[1](x)[:,:2].T/3.5
    return np.stack([p,r,p*p,r*r,p*r],-1)
def flexible(r,u,y,test,truth,feature,no_feedback=False,predict=False):
    # Identical ridge, offset, clipping and rollout to the stage 22 short fit.
    def make(x):
        f=feature(x)
        return np.concatenate([np.ones_like(x[:,:,:1]),x,f],-1)
    z=y-r.mean(0)
    prev=last(z)
    if no_feedback:prev*=0
    x=np.concatenate([prev,make(u)],-1).reshape(len(u)*8,-1)
    p=np.full(x.shape[1],.08);p[:5]*=3.5
    w=reg(x,z.reshape(-1,5),p)
    limit=np.maximum(.8,2.2*abs(z).max((0,1)))
    h=np.zeros((len(test),5))
    for a in (make(test)@w[5:]).transpose(1,0,2):
        h=np.clip(a+h@w[:5],-limit,limit)
    if predict:return h+r.mean(0)
    return mae(h+r.mean(0),truth)

def compare(q,lookup):
    c,i=q['sid'];g=int(i)
    r,sets,test,truth=data(q)
    src=q['src'];op=q['pair']
    assert op[0]=='pair'
    source_err=float(src.get('main8',src.get('main')))
    prior=float(src['prior']);threshold=float(src['threshold'])
    # Gate hierarchy is exhaustive, other stages never enter it.
    why='prior sufficient' if prior<=threshold else 'no numeric candidate' if not int(src['possible']) else 'not selected or failed ablation' if not int(src['confirmed']) else 'confirmed'
    if int(src['possible']) and not int(src['confirmed']):
        col='8' if 'main8' in src else ''
        assert not int(src['novel']) and source_err<=threshold and win(source_err,prior,float(src['clear'+col]),float(src['instant'+col]))
        why='topology already proposed'
    row=dict(stream=q['sid'],panel=c,round=q['t']+1,C=source_err,prior=prior,threshold=threshold,C_gate=why,
             C_confirmed=int(src['confirmed']),C_saved=int(q['source_op'] is not None),C_pair=int(q['source_op']==op))
    if c=='m':
        r0,a,x,t=data(q,True)
        assert q['source_op']==op
        m=Model(op,r0,*a['base'])
        assert abs(mae(m.rollout(x)[:,-1],t)-source_err)<1e-9
        row.update(shape=shape(op),operator=op[1][0]['op'],C_sensor_copy=mae(m.rollout(test)[:,-1],truth))
    for label,(u,y) in sets.items():
        def loss(o,erase=False):
            return mae(Model(o,r,u,y,erase).rollout(test)[:,-1],truth)
        borrowed=loss(op)
        scratch=loss(['pair',coupled.propose(r,u,y)])
        row[label+'_C_pair']=borrowed
        row[label+'_local_pair']=scratch
        if label=='active' or (label=='base' and 'short' in q):
            full=label=='active'
            z=q['active' if full else 'short']
            val=lambda k:float(z[k+'8' if full else k])
            for k in ('main','noreuse','stage21','cold'):row[label+'_'+k]=val(k)
            row[label+'_strict']=int(z['strict'])
            row[label+'_joint']=int(z['strict'])*int(src['confirmed'])
            row[label+'_selectedC']=int(z['from_c'])
            if q['source_op'] is None:
                assert int(z['from_c'])==0
                row[label+'_R_gate']='no stored C'
            else:
                actual=q['source_op']
                pushed=loss(actual)
                m=Model(actual,r,u,y);m.erase=True
                clear=mae(m.rollout(test)[:,-1],truth)
                fixed=float(z['best_fixed'] if full else z['fixed_best'])
                winning=win(pushed,val('noreuse'),val('cold'),val('stage21'),fixed,clear,loss(actual,True))
                row[label+'_forced']=pushed
                row[label+'_forced_strict']=winning
                if int(z['from_c']):
                    assert abs(val('main')-pushed)<1.e-9 and int(z['strict'])==winning
                row[label+'_R_gate']=('strict' if int(z['strict']) else
                    'missed beneficial donor' if winning else
                    'insufficient vs local controls' if not win(pushed,val('noreuse'),val('cold')) else 'other margin failed')
        if label=='base' and c=='m':
            # All seven alternate donors learned in the same round on other builds.
            cost={j:loss(lookup['m'+str(g^j),q['t']]['pair']) for j in range(1,8)}
            disconnected=deepcopy(op);disconnected[1][0]['cross']=[0.,0.]
            assert abs(flexible(r,u,y,test,truth,lambda x:transform(op,x))-borrowed)<1e-9
            true=lambda x:np.stack([oracle(g,x[:,:j]) for j in range(1,x.shape[1]+1)],1)
            m=Model(op,r,u,y);m.erase=True
            # Mirror only the state input; no second donor, no changes to raw command terms.
            mirror=lambda v:transform(op,v*np.asarray([1.,-1.]))
            row['mirror']=flexible(r,u,y,test,truth,mirror)
            # Conditional, retrospective one-step decision between two pre-fitted models.
            # Both hypotheses have equal status. The experiment designer sees no true labels.
            rng=np.random.default_rng([231226,g,q['t']])
            batches=64
            pool=rng.uniform(-1.,1.,(batches,64,8,2))
            flat=pool.reshape(-1,8,2)
            y1=Model(op,r,u,y).rollout(flat)[:,-1].reshape(batches,64,5)
            y2=flexible(r,u,y,flat,None,mirror,predict=True).reshape(batches,64,5)
            disp=np.abs(y1-y2).mean(2)
            picks={'gap':disp.argmax(1),'uniform':np.zeros(batches,dtype=int),
                   'cover':((pool[:,:,None]-u[None,None])**2).mean((3,4)).min(2).argmax(1)}
            noise=rng.normal(0,.06,(batches,5))
            model=devices(c,g)[3]
            for k,ids in picks.items():
                idx=(np.arange(batches),ids)
                audit=model(pool[idx])+noise
                gap=np.abs(y2[idx]-audit).mean(1)-np.abs(y1[idx]-audit).mean(1)
                row['mirror_reject_'+k]=float((gap>0).mean())
                row['mirror_margin_'+k]=float(gap.mean())
            row['pass_same_arch']=win(borrowed,scratch)
            row['joint_same_arch']=row['base_joint']*win(borrowed,scratch)
            row.update(alternate_mean=mean(cost.values()),flip_angle=cost[1],flip_gap=cost[2],flip_rate=cost[4],
                no_cross=loss(disconnected),no_quadratic=flexible(r,u,y,test,truth,lambda x:transform(op,x)[:,:,:2]),
                no_output_lag=flexible(r,u,y,test,truth,lambda x:transform(op,x),True),
                oracle_hidden=flexible(r,u,y,test,truth,true),clear=mae(m.rollout(test)[:,-1],truth),clear_refit=loss(op,True))
    return row

def group(rows,name):
    from collections import Counter
    q=dict(group=name,n=len(rows))
    for k in ('C_gate','active_R_gate','base_R_gate'):
        if not all(k in v for v in rows):continue
        for item,n in Counter(v[k] for v in rows).items():q[k+'_'+item.replace(' ','_')]=n
    for k in rows[0]:
        if k=='round' or not isinstance(rows[0][k],(float,int)):continue
        if all(k in r for r in rows):q[k]=mean(r[k] for r in rows)
    return q

def main():
    cases=json.loads(ARCH.read_text('utf8'))
    lookup={(q['sid'],q['t']):q for q in cases}
    assert len(cases)==len(lookup)==192
    detail=[compare(q,lookup) for q in cases]
    save(P/'results/case_rows.csv',detail)
    groups=[]
    for c in 'ijklmn':
        a=[q for q in detail if q['panel']==c and q['round']<=3]
        groups.append(group(a,c+'_first3'))
        print(c,[(k,v) for k,v in groups[-1].items() if 'gate' in k])
    for sid in ['m','m2','n']:
        a=[q for q in detail if q['stream'].startswith(sid)]
        groups.append(group(a,sid+'_all6'))
        print(sid,[(k,round(v,5)) for k,v in groups[-1].items() if isinstance(v,float)])
    save(P/'results/case_summary.csv',groups)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--extract':extract(Path(sys.argv[2]))
    main()
