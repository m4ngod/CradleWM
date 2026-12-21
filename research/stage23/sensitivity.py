"""Post-lock sensitivities. No candidate training or selection from clean scores.

The controlled coverage comparator uses the same pool, instrument noise,
frozen C/D fits, and measurement rule. Only its reference actions change
from D alone to C and D together. Changing the donor surcharge cannot
promote a losing donor, so all required predictions are already sealed.
The two bootstrap draws and nominal cutoffs duplicate the locked tests.
Additional contrasts are diagnostic, not new confirmatory tests.
"""
from run import *

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-10)

def conditional(record,mode):
    z=[record[x+'_'+mode]['z'] for x in 'cd']
    assert record['c_'+mode]['i']==record['d_'+mode]['i']
    loss=lambda v: 1.0 if v>0 else .5 if v==0 else 0.0
    return dict(i=record['c_'+mode]['i'],zC=z[0],zD=z[1],
        error=(loss(z[0])+loss(-z[1]))/2,
        correct=(int(z[0]<-1.645)+int(z[1]>1.645))/2,
        wrong=(int(z[0]>1.645)+int(z[1]<-1.645))/2)

def verify_record(a,b):
    assert a['i']==b['i']
    for k in ('a','b','obs','z'):close(a[k],b[k])

def process(task):
    job,scores=task
    root,c,g,s=job
    sid=c+str(g)
    path=root/(sid+'_'+str(s))
    logs=info(path)
    seq=sequence(c,g)
    with np.load(path/'paid.npz') as db:
        samples=[[db[str(k)+'_'+v] for v in 'ruy'] for k in range(5)]
    for z,p in zip(logs,samples,strict=True):assert z['paid']==key(p)
    # Only the Stage 21 fallback has a hidden history that requires replay.
    oldfits={}
    if any(logs[k]['winner']=='previous' for k in (1,2)):
        prev_agent=prev.Agent()
        for k in range(3):
            w,*_=prev_agent.update(*samples[k])
            assert logs[k]['legacy']['name']==w.name
            oldfits[k]=w.m
    pair=[]
    for k in (1,2):
        z=logs[k];who=z['winner'];p=samples[k]
        if who=='previous':m=oldfits[k]
        elif who in FIX:m=fixed_set(*p)[who]
        else:m=build(z['op'],*p)
        pair.append(m)
    devices=dict(c=seq[1][1],d=seq[2][1])
    seed=[ord(c),g,s,2]
    orig=challenge(*pair,devices,seed,samples[2][1])
    union=challenge(*pair,devices,seed,np.concatenate([samples[1][1],samples[2][1]]))
    assert set(orig)==set(logs[2]['pair'])==set(union)
    for label,v in orig.items():
        verify_record(v,logs[2]['pair'][label])
        if not label.endswith('_cover') or v['i']==union[label]['i']:
            verify_record(v,union[label])
    # Even when the projected histories differ, the measurement noise is identical.
    pool=generate_pool([230104,*seed])
    for name,dev in devices.items():
        def residual(entry):
            return np.asarray(entry['obs'])-measure(dev,pool[entry['i']])
        close(residual(orig[name+'_cover']),residual(union[name+'_cover']))
    row=dict(stream=sid,panel=c,rep=s,role='C')
    for mode in ['active','random','cover','union']:
        metrics=conditional(union,'cover') if mode=='union' else conditional(orig,mode)
        for key0,v in metrics.items():
            field=mode+'_'+key0
            row[field]=v
            if mode!='union' and key0!='i':close(v,float(scores['C'][field]))
    row['changed']=int(row['cover_i']!=row['union_i'])
    out=[row]
    calls=json.loads((path/'gallery.json').read_text('utf8'))
    donors=gallery(root,c,g,s)
    for k,rec in zip((3,4),calls,strict=True):
        role=seq[k][0]
        row=scores[role]
        assert rec['k']==k and rec['order']==['local',*donors]
        old_costs=rec['scores']
        assert old_costs['local']==logs[k]['cold_cost']
        for label,d in donors.items():close(score_op(d['op'],*samples[k]),old_costs[label])
        before=min(rec['order'],key=old_costs.get)
        assert rec['winner']==before==row['foreign_source']
        new_costs={label:v+(.010 if label!='local' else 0.) for label,v in old_costs.items()}
        after=min(rec['order'],key=new_costs.get)
        assert after=='local' or after==before
        initial=float(row['foreign']);cold=float(row['cold8'])
        if before=='local':close(initial,cold)
        else:
            assert rec['digest']==key(donors[before]['op'])
            m=build(donors[before]['op'],*samples[k])
            x=test(c,g,s,k,8)
            close(initial,mae(m.rollout(x)[:,-1],seq[k][1](x)))
        strict=int(row['foreign_strict'])
        out.append(dict(stream=sid,panel=c,rep=s,role=role,changed=int(before!=after),
            donors=len(donors),original=before,repriced=after,local=cold,
            original_cost=old_costs[before],local_cost=old_costs['local'],repriced_cost=new_costs[after],
            foreign004=initial,foreign014=initial if after!='local' else cold,
            use004=int(before!='local'),use014=int(after!='local'),strict004=strict,
            strict014=strict if after!='local' else 0))
    return out

def summarize(rows,original):
    subjects=[c+str(g) for c in CODES for g in range(8)]
    rng=np.random.default_rng(230103)
    draws=[rng.integers(0,8,(30000,n,8))+np.arange(4)[None,:,None]*8 for n in (4,1)]
    def limits(d,sample):return np.quantile(d[sample].mean((1,2)),[.0025,.9975])
    cases=[('C','active_error','cover_error',10),('C','active_error','union_error',None),
           ('C','union_error','cover_error',None)]
    for role in 'RN':
        cases.extend([(role,'foreign004','local',5 if role=='R' else None),
                      (role,'foreign014','local',None),(role,'foreign014','foreign004',None)])
    table=[]
    for role,left,right,reference in cases:
        part=[v for v in rows if v['role']==role]
        assert len(part)==96
        def means(k):
            return np.array([mean(v[k] for v in part if v['stream']==sid) for sid in subjects])
        a=means(left);b=means(right);d=a-b
        lo,hi=limits(d,draws[0]);block_lo,block_hi=limits(d,draws[1])
        v=dict(role=role,left=left,control=right,mean=a.mean(),ref=b.mean(),delta=d.mean(),
            lo=lo,hi=hi,block_lo=block_lo,block_hi=block_hi,
            streams=32,visits=96,changed=sum(x['changed'] for x in part))
        if role=='C':
            for pol in ('active','cover','union'):
                for label in ('correct','wrong'):
                    idx=pol+'_'+label
                    v[idx]=mean(x[idx] for x in part)
        else:
            for k in ('use004','use014','strict004','strict014'):
                v[k]=sum(x[k] for x in part)
                if k.startswith('strict'):
                    v[k+'_families']=','.join(sorted({x['panel'] for x in part if x[k]}))
        if reference:
            for k in ('mean','ref','delta','lo','hi','block_lo','block_hi'):
                close(v[k],float(original[reference][k]))
        table.append(v)
    return table

def main():
    root=P/'runs';dest=P/'results'
    seal=root/'forecasts.lock'
    assert seal.is_file() and (dest/'main'/'inputs.json').is_file()
    m=json.loads((dest/'main'/'inputs.json').read_text('utf8'))
    assert m==dict(design=lock(),study=lock('study'),forecasts=sha(seal))
    before=json.loads(seal.read_text('utf8'))
    assert hashes(root)==before
    all_scores=read(dest/'main'/'scores.csv')
    idx={(r['stream'],int(r['rep']),r['role']):r for r in all_scores}
    assert len(idx)==len(all_scores)==288
    tasks=[(j,{r:idx[j[1]+str(j[2]),j[3],r] for r in 'CRN'}) for j in jobs(root)]
    with ProcessPoolExecutor(6) as executor:
        rows=[v for block in executor.map(process,tasks) for v in block]
    assert hashes(root)==before and lock('study')==m['study']
    summaries=summarize(rows,{int(r['test']):r for r in read(dest/'main'/'tests.csv')})
    save(dest/'sensitivity.csv',summaries)
    save(dest/'sensitivity_rows.csv',rows)
    print('Verified 96 C/D duels, 192 foreign choices and original tests 5 and 10.')
if __name__=='__main__':main()
