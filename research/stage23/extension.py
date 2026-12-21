"""Exploratory balance induction. Always run after the primary study, never substitutes for it."""
from run import *
import balance23 as flows
EX='def'
OUT=P/'results'/'extension'
def verify(seal=False):
    lock('study')
    paths=['balance23.py','extension.py','EXTENSION.md','study.lock','worlds/panel_e.py','worlds/panel_f.py']
    m={a:sha(P/a) for a in paths}
    ref=P/'extension.lock'
    if seal:
        with ref.open('x',encoding='utf8') as f:f.write(dump(m))
    assert json.loads(ref.read_text('utf8'))==m
    return sha(ref)
class Flow(Cascade):
    def features(self,u):
        h=flows.features(self.op,u,self.erase)
        return np.concatenate([np.ones_like(u[...,:1]),u,h],-1)
def choose(r,u,y,mem):
    scores={'local':.014,**{k:.004 for k in mem}}
    for j in range(3):
        v=np.arange(len(u))%3==j
        fit=r,u[~v],y[~v]
        for k,op in {'local':flows.propose(*fit),**mem}.items():
            scores[k]+=risk(Flow(op,*fit).rollout(u[v]),y[v])/3
    spec=flows.propose(r,u,y)
    return spec,scores
def control(m,fit):
    r,u,y=fit
    np.testing.assert_allclose(flows.features(m.op,u,True),
        flows.features(m.op,u.reshape(-1,1,2)).reshape(len(u),8,-1),rtol=1.e-10,atol=1.e-10)
    z=deepcopy(m);z.erase=True
    return z,Flow(m.op,*fit,True)
def stream(job):
    path,c,g,s=job;stem=c+str(g)+'_'+str(s);name=path/stem;name.mkdir()
    shadow=Agent();shadow.old=RecordLocal()
    P0={};past=set();log=[];pred={};samples={}
    for k,(_,f) in enumerate(sequence(c,g)):
        fit=paid(f,c,g,s,k)
        tag=str(k)+'_'
        samples.update({tag+n:x for n,x in zip('ruy',fit)})
        z,models,arms,prior,more=shadow.train(*fit)
        spec,loss=choose(*fit,P0)
        scores={'shadow':z['values'][z['winner']],**loss}
        winner=min(scores,key=scores.get)
        blocked=min(['shadow','local'],key=scores.get)
        sig=key(flows.topology(spec));seen=sig in past
        past.add(sig)
        fitmap={'shadow':arms['main'],'local':Flow(spec,*fit),**{i:Flow(op,*fit) for i,op in P0.items()}}
        m=fitmap[winner]
        log.append(dict(k=k,paid=z['paid'],shadow=z['winner'],scores=scores,order=list(scores),
            local=spec,winner=winner,seen=seen,topology=sig,cold=local_cost(shadow,z),blocked=blocked,
            op=None if winner=='shadow' else m.op))
        if winner=='local':P0=dict(list({**P0,'use'+str(k):spec}.items())[-4:])
        if k in (0,2):continue
        ab=dict(main=m,blocked=fitmap[blocked],cold=arms['cold'],stage21=arms['stage21'],**fitmap)
        if winner!='shadow':ab['clear'],ab['instant']=control(m,fit)
        else:ab['clear']=ab['instant']=m
        for h in (8,32):
            x=test(c,g,s,k,h)
            for key0,a in ab.items():
                pred[tag+key0+str(h)]=a.rollout(x)[:,-1]
            if h==8:
                pred[tag+'fixed']=np.stack([models[n].rollout(x)[:,-1] for n in FIX])
                if k==1:
                    before=prior+[models[q] for q in z['choices']]+[v for n,v in fitmap.items() if n.startswith('use')]
                    pred[tag+'prior']=np.stack([v.rollout(x)[:,-1] for v in before])
    assert all(np.isfinite(v).all() for v in pred.values())
    (name/'log.json').write_text(dump(log),encoding='utf8')
    np.savez(name/'pred.npz',**pred);np.savez(name/'paid.npz',**samples)
    return stem
def source(path,c,g,s):
    return json.loads((path/(c+str(g)+'_'+str(s))/'log.json').read_text('utf8'))
def borrow(job):
    path,c,g,s=job;name=path/(c+str(g)+'_'+str(s))
    ops={t:source(path,t,g,s)[1]['local'] for t in EX if t!=c}
    v=source(path,c,g,s);rec=[];pred={}
    with np.load(name/'paid.npz') as db:
        for k in (3,4):
            tag=str(k)+'_'
            fit=tuple(db[tag+n] for n in 'ruy')
            assert key(list(fit))==v[k]['paid']
            scores=dict(cold=v[k]['cold'],local=v[k]['scores']['local'])
            for i,op in ops.items():
                loss=.014
                r,u,y=fit
                for j in range(3):
                    val=np.arange(len(u))%3==j
                    loss+=risk(Flow(op,r,u[~val],y[~val]).rollout(u[val]),y[val])/3
                scores[i]=loss
            order=list(scores);winner=min(order,key=scores.get)
            rec.append(dict(k=k,scores=scores,winner=winner,order=order,local=min(order[:2],key=scores.get)))
            x=test(c,g,s,k,8)
            for i,op in ops.items():
                model=Flow(op,*fit)
                pred[tag+i]=model.rollout(x)[:,-1]
                if winner==i:
                    a,b=control(model,fit)
                    pred[tag+'erase']=a.rollout(x)[:,-1]
                    pred[tag+'reset']=b.rollout(x)[:,-1]
    (name/'foreign.json').write_text(dump(rec),encoding='utf8')
    np.savez(name/'cross.npz',**pred)
def grade(job):
    path,c,g,s=job;sid=c+str(g);name=path/(sid+'_'+str(s))
    decisions=source(path,c,g,s);rec=json.loads((name/'foreign.json').read_text('utf8'))
    rows=[];past=set()
    with np.load(name/'pred.npz') as db,np.load(name/'cross.npz') as ext:
        for k,(role,f) in enumerate(sequence(c,g)):
            z=decisions[k];w=z['winner'];tag=str(k)+'_'
            assert z['k']==k and w==min(z['order'],key=z['scores'].get)
            assert z['seen']==(z['topology'] in past)
            if w.startswith('use'):
                p=int(w[3:]);assert p<k and decisions[p]['winner']=='local' and z['op']==decisions[p]['local']
            past.add(z['topology'])
            if k in (0,2):continue
            row=dict(stream=sid,panel=c,rep=s,role=role,winner=w,shadow=z['shadow'],shape=z['topology'],
                family=z['local']['kind'],fresh=int(not z['seen']),saved=int(w=='local'),reused=int(w=='use1'))
            for h in (32,8):
                truth=f(test(c,g,s,k,h))
                for q in ['main','shadow','local','blocked','cold','stage21','clear','instant']:
                    row[q+str(h)]=mae(db[tag+q+str(h)],truth)
                assert abs(row['main'+str(h)]-mae(db[tag+w+str(h)],truth))<1.e-10
            best=lambda n:float(abs(db[tag+n]-truth).mean((1,2)).min())
            row['fixed']=best('fixed')
            a=row['main8']
            if role=='C':
                b=best('prior');l=line(truth)
                assert b<=row['shadow8']+1.e-10
                row.update(prior=b,threshold=l,eligible=int(b>l),
                    possible=int(b>l>=row['local8'] and win(row['local8'],b)),
                    confirmed=int(w=='local' and not z['seen'] and b>l>=a and win(a,b,row['clear8'],row['instant8'])))
            if role=='R':
                row['strict']=int(w=='use1' and win(a,*(row[t] for t in ('shadow8','blocked8','cold8','fixed','local8','stage218','clear8','instant8'))))
                q=rec[k-3];v=q['winner'];assert v==min(q['order'],key=q['scores'].get)
                donor_losses={d:mae(ext[tag+d],truth) for d in EX if d!=c}
                loc=row[q['local']+'8']
                row.update(source=v,foreign_used=int(v in donor_losses),local_only=loc,foreign=loc,foreign_strict=0,
                    best_foreign=min(donor_losses.values()),potential=win(min(donor_losses.values()),loc,row['local8'],row['fixed']))
                if v in donor_losses:
                    e=donor_losses[v]
                    row.update(foreign=e,foreign_strict=win(e,loc,row['local8'],row['fixed'],mae(ext[tag+'erase'],truth),mae(ext[tag+'reset'],truth)))
            rows.append(row)
    return rows
def main(path,n):
    stamp=verify();path.mkdir(exist_ok=False)
    tasks=[(path,c,g,s) for c in EX for g in range(8) for s in range(6,9)]
    with ProcessPoolExecutor(n) as pool:
        for j,_ in enumerate(pool.map(stream,tasks),1):
            if j%12==0:print(j,'of',len(tasks),flush=True)
        list(pool.map(borrow,tasks))
    files=lambda:{f.relative_to(path).as_posix():sha(f) for f in sorted(path.glob('*/*')) if f.is_file()}
    checks=files();assert len(checks)==360 and verify()==stamp
    OUT.mkdir(exist_ok=False)
    (OUT/'forecasts.lock').write_text(dump(checks),encoding='utf8')
    (OUT/'decisions.jsonl').write_text(''.join(dump(dict(stream=c+str(g),rep=s,log=source(path,c,g,s),
        gallery=json.loads((path/(c+str(g)+'_'+str(s))/'foreign.json').read_text('utf8'))))+'\n'
        for _,c,g,s in tasks),encoding='utf8',newline='\n')
    with ProcessPoolExecutor(n) as pool:rows=[r for v in pool.map(grade,tasks) for r in v]
    assert len(rows)==216 and checks==files()
    idx={(q['stream'],q['rep'],q['role']):q for q in rows}
    for r in rows:
        if r['role']=='R':r['joint']=r['strict']*idx[r['stream'],r['rep'],'C']['confirmed']
    save(OUT/'scores.csv',rows)
    tab=[]
    for c in EX:
        for role in 'CRN':
            a=[r for r in rows if r['role']==role and r['panel']==c]
            v=dict(panel=c,role=role,n=len(a))
            for k in ('main8','main32','shadow8','shadow32','local8','cold8','blocked8','local_only','foreign','best_foreign','threshold','prior'):
                if k in a[0]:v[k]=mean(r[k] for r in a)
            for k in ('saved','reused','eligible','possible','confirmed','strict','joint','foreign_used','foreign_strict','potential'):
                if k in a[0]:v[k]=sum(r[k] for r in a)
            if role=='R':v['triple']=','.join(c+str(g) for g in range(8) if all(idx[c+str(g),s,'R']['joint'] for s in range(6,9)))
            tab.append(v)
    save(OUT/'summary.csv',tab)
if __name__=='__main__':
    if sys.argv[1]=='seal':print(verify(True))
    else:main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
