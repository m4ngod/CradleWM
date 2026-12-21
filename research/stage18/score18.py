"""Offline analysis of sealed Stage 18 forecasts. No evaluation feedback to learners."""
from run18 import *
from itertools import chain
import csv
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def jlines(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
def win(e,b):return int(e<=min(.9*b,b-.05))
def jobs(base):return [(base,p,c,g) for p in POLICIES for c in 'abcd' for g in range(8)]
def seal(base):
    verify(True)
    hashed={}
    for _,p,c,g in jobs(base):
        d=base/p/(c+str(g))
        assert (d/'complete').read_text()=='11'
        for name in ('pred.npz','obs.npz','log.jsonl','memory.jsonl','complete'):
            path=d/name
            hashed[path.relative_to(base).as_posix()]=sha(path)
    lock=base/'forecasts.lock'
    if not lock.exists():
        with lock.open('x',newline='\n') as f:f.write(json.dumps(hashed,sort_keys=True,indent=1)+'\n')
    assert json.loads(lock.read_text())==hashed
    return sha(lock)
def verify_history(f,pol,c,g,physics=None):
    logs=jlines(f/'log.jsonl');states=jlines(f/'memory.jsonl')
    assert len(logs)==len(states)==11
    prev=Agent().record()
    with np.load(f/'obs.npz') as obs:
        for k,(d,s) in enumerate(zip(logs,states)):
            assert d['before']==digest(prev) and d['after']==digest(s)
            assert s['clock']==k+1 and len(s['rows'])<=K and len(s['lex'])<=LIM
            assert all(j in [x['id'] for x in prev['rows']+prev['lex']] for j in d['proposal']['src'])
            for b in s['rows']:
                assert digest(b['model'])==logs[b['id']]['proposal']['key']
                for item in ['u','y']:np.testing.assert_array_equal(b[item],obs[str(b['id'])+item][:3])
            for item in s['lex']:
                assert digest(item['op']) in logs[item['id']]['added']
            r,u,y=[obs[str(k)+t] for t in 'ruy']
            assert d['checksum']==digest([r,u,y])
            actions,eps,cap,auto=schedule(c,g,k,pol)
            assert len(u)==d['n']<=cap and d['paid']==4+8*len(u)
            assert len(u)==cap or (auto and len(u) in (1,2,3,6))
            np.testing.assert_array_equal(u,actions[:len(u)])
            if physics is not None:
                f0=physics[order(c,g)[k]]
                np.testing.assert_allclose(r,f0(np.empty((4,0,2)))+eps[:4],atol=1e-9)
                gold=np.stack([f0(u[:,:t]) for t in range(1,9)],axis=1)
                np.testing.assert_allclose(y,gold+eps[4:d['paid']].reshape(-1,8,5),atol=1e-8)
            if auto:
                for n,reason in d['checks']:
                    if n<6:
                        zs=precheck(prev['rows'],u[:n],y[:n])
                        assert reason==zs
                        if zs:assert n==len(u) and d['why']==zs
                    if n==6:assert (reason<.145)==(len(u)==6)
            prev=s
    return logs,states
def audit_cross(p,bank):
    if p['action']!='swap':return
    i,j=p['src']
    old={b['id']:Box.load(b['carrier']) for b in bank}
    a,b=old[i],old[j]
    w=Box(replace(a.base,drive=b.base.drive,link=b.base.link))
    assert w.key()==p['key'] and not w.base.ex and w.op is None

def evaluate(job):
    root,pol,c,g=job;sid=c+str(g);f=root/pol/sid
    fs=sequence(c,g);route=order(c,g)
    logs,mem=verify_history(f,pol,c,g,fs)
    rows=[];seen=set();idx2=route.index(2);idx3=route.index(3);idx4=route.index(4)
    with np.load(f/'obs.npz') as obs,np.load(f/'pred.npz') as pred:
        for k,kind in enumerate(route):
            d=logs[k];p=d['proposal'];src=p['src'];a=p['action']
            prev=mem[k-1] if k else Agent().record()
            bank=prev['rows']
            w=Box.load(d['model'])
            assert w.key()==p['key'] and w.parts()==p['parts']
            row=dict(policy=pol,panel=c,stream=sid,visit=k,role=ROLES[kind],n=d['n'],paid=d['paid'],
                     stop=d['why'],action=a,source=','.join(map(str,src)),generated=int(d['generated']),
                     new_entry=len(d['added']),lex=len(mem[k]['lex']),slots=len(mem[k]['rows']))
            for h in (8,32):
                t=tests(c,g,k,h);y=fs[kind](t)
                for name in (*ARMS,'legacy'):
                    id=str(k)+'_'+name+str(h)
                    if name=='legacy' and pol!='full':row[name+str(h)]='';continue
                    z=pred[id]
                    assert z.shape==(128,5) and np.isfinite(z).all()
                    row[name+str(h)]=deviation(y,z)
                np.testing.assert_allclose(w.rollout(t)[:,-1],pred[str(k)+'_cwm'+str(h)],atol=1e-9)
            test=tests(c,g,k,8);truth=fs[kind](test)
            v=row['cwm8']
            props=d['proposals'];M=pred[str(k)+'_menu']
            assert len(M)==len(props) and np.isfinite(M).all()
            errs=abs(M-truth).mean((1,2))
            assert any(r['key']==p['key'] and abs(e-v)<1e-7 for r,e in zip(props,errs))
            for opt in props:audit_cross(opt,bank)
            old=float(min(e for r,e in zip(props,errs) if r['action']!='invent'))
            post=[float(e) for r,e in zip(props,errs) if r['action']=='invent']
            line=.2*max(.1,float(np.sqrt(np.mean((truth-truth.mean(0))**2))))
            program=w.op
            recurrent=bool(program) and stateful(program)
            branch=bool(program) and any(z[0]=='if' for z in program['code'])
            novel=bool(program) and a=='invent' and digest(shape(program)) not in seen
            for opt in props:
                if opt['op']:seen.add(digest(shape(opt['op'])))
            qualifies=novel and recurrent and branch
            useful=int(qualifies)*win(v,min(row['no_invent8'],row['static8']))
            row.update(uses_op=int(bool(program)),recurrent=int(recurrent),branch=int(branch),
               chosen_new=int(a=='invent'),novel=int(novel),new_stateful=int(qualifies),useful=useful,
               reset_hurts=int(recurrent)*win(v,row['no_register8']),confirmed=useful*win(v,row['no_register8']),
               reuse=int(a=='reuse'),reuse_win=0,from_hard=0,from_hard_win=0,eligible=0,solved=0,discovery=0,
               old=old,best_new=min(post) if post else '',line=line,located=0,strict=0,beats_cold=0,
               base='',join=0,available=0,cross=0,on_target='',reverse='',cross_win=0,retained=0,restored=0)
            if a=='reuse':
                assert len(src)==1 and any(b['id']==src[0] and b['op']==program for b in prev['lex'])
                row['reuse_win']=win(v,min(row['no_reuse8'],row['cold8']))
                row['from_hard']=int(kind==10 and src==[6])
                row['from_hard_win']=row['reuse_win']*row['from_hard']
            if kind in (2,3,4):
                initial=Box.load(logs[0]['model'])
                row['base']=deviation(initial.rollout(test)[:,-1],truth)
                ok=src==[0] and a==ROLES[kind]
                if ok:
                    changed={q for q,z in initial.parts().items() if p['parts'][q]!=z}
                    if kind==3:
                        u=obs[str(k)+'u']
                        correct=np.flatnonzero(np.max(abs(fs[0](u)-fs[3](u)),axis=0)>1.e-7)
                        actual=np.flatnonzero((w.base.sensor!=initial.base.sensor).any(0))
                        ok=changed=={'sensor'} and len(correct)==1 and np.array_equal(actual,correct)
                    if kind==2:ok=changed=={'state'}
                    if kind==4:ok=bool(changed) and changed<={'time','link'}
                row['located']=int(ok);row['strict']=int(ok)*win(v,row['base'])
                row['beats_cold']=row['strict']*win(v,row['cold8'])
            if kind==5:
                valid=[0,idx2,idx3,idx4]
                right=all(rows[i]['located'] for i in valid[1:])
                row['available']=int(right and any(q['action']=='join' and q['src']==valid for q in props))
                if a=='join' and src==valid and right:
                    for key,idx in [('state',idx2),('sensor',idx3),('time',idx4),('link',idx4),
                                    ('drive',0),('op',0),('coeff',0)]:
                        assert p['parts'][key]==logs[idx]['proposal']['parts'][key]
                    row['join']=1
                    row['strict']=win(v,min(row['no_cross8'],row['either8'],row['cold8']))
            if kind==6:
                row['eligible']=int(old>line);row['solved']=int(v<=line)
                row['discovery']=int(qualifies)*row['eligible']*row['solved']*win(v,old)
            if kind==8:
                key=logs[g%2]['proposal']['key']
                row['retained']=int(any(digest(b['model'])==key for b in bank))
                row['restored']=int(p['key']==key)
            if kind==9:
                for q,e in zip(props,errs):
                    if q['action']!='swap':continue
                    if q['src']==[0,1]:
                        source=[Box.load(next(b['carrier'] for b in bank if b['id']==i)).base for i in (0,1)]
                        F=[(m.drive@m.link.reshape(2,-1,5)) for m in source]
                        assert not np.allclose(*F) and not np.allclose(source[0].w,source[1].w)
                        row.update(available=1,on_target=float(e))
                    if q['src']==[1,0]:row['reverse']=float(e)
                row['cross']=int(a=='swap' and src==[0,1])
                row['cross_win']=row['cross']*win(v,min(row['no_cross8'],row['either8'],row['cold8']))
            rows.append(row)
    return rows

MAIN=[('few','few',n,'8') for n in ['cold','either','sysid','sysid_cold','no_cross']]+[
   ('auto','full','cwm','8'),('auto','six','cwm','8'),('auto','auto','sysid','8'),
   ('auto','full','cwm','32'),('auto','full','cost','paid'),
   ('full','full','static','8'),('full','full','legacy','8')]
def report(rows,out):
    groups={p:[q for q in rows if q['policy']==p and q['visit']>=2] for p in POLICIES}
    assert all(len(z)==288 for z in groups.values())
    samples=np.random.default_rng(1807351).integers(0,8,(20000,4,8))
    tests=[]
    for p,q,m,h in MAIN:
        def per(policy,name):
            nums=np.array([float(r[name+h]) if h!='paid' else r['paid']/100 for r in groups[policy]])
            return nums.reshape(4,8,9).mean(-1)
        a,b=per(p,'cwm'),per(q,m)
        delta=a-b
        est=delta[np.arange(4)[None,:,None],samples].mean((1,2))
        lo,hi=np.quantile(est,[.025/12,1-.025/12])
        tests.append(dict(policy=p,reference=q,method=m,h=h,new=a.mean(),base=b.mean(),delta=delta.mean(),
           lo=lo,hi=hi,wins=int((delta<0).sum()),ties=int((delta==0).sum()),losses=int((delta>0).sum())))
    write(out/'primary.csv',tests)
    means=[];counts=[];budgets=[];hard=[]
    for p,grp in groups.items():
        pool=[s for s in rows if s['policy']==p]
        for name in ['post','all','support','familiar',*ROLES,*'abcd']:
            if name=='post':xs=grp
            elif name=='all':xs=pool
            elif name=='support':xs=[r for r in pool if r['visit']<2]
            elif name=='familiar':xs=[r for r in grp if r['role'] not in ('hard','decoy')]
            elif name in 'abcd':xs=[r for r in grp if r['panel']==name]
            else:xs=[r for r in pool if r['role']==name]
            for h in ('8','32'):
                means.append(dict(policy=p,part=name,h=h,n=len(xs),traces=np.mean([r['n'] for r in xs]),
                  vectors=np.mean([r['paid'] for r in xs]),
                  **{m:np.mean([s[m+h] for s in xs]) if xs[0][m+h]!='' else '' for m in (*ARMS,'legacy')}))
            indicators='generated new_entry uses_op recurrent branch chosen_new novel new_stateful useful reset_hurts confirmed reuse reuse_win from_hard from_hard_win eligible solved discovery located strict beats_cold join available cross cross_win retained restored'.split()
            counts.append(dict(policy=p,part=name,n=len(xs),**{m:sum(r[m] for r in xs) for m in indicators}))
        for n in (1,2,3,6,12):
            xx=[r for r in grp if r['n']==n]
            budgets.append(dict(policy=p,traces=n,n=len(xx),mae=np.mean([r['cwm8'] for r in xx]) if xx else '',
                           **{reason:sum(r['stop']==reason for r in xx) for reason in ['match','scale','initial','accurate','cap']}))
        for scope in ['all','eligible']:
            xs=[r for r in grp if r['role']=='hard' and (scope=='all' or r['eligible'])]
            for arm in (*ARMS,'legacy'):
                if arm=='legacy' and p!='full':continue
                hard.append(dict(policy=p,subset=scope,arm=arm,n=len(xs),
                    mae=np.mean([s[arm+'8'] for s in xs]) if xs else '',
                    clears=sum(s[arm+'8']<=s['line'] for s in xs),
                    best_new_passes=sum(s['best_new']!='' and s['best_new']<=s['line'] for s in xs),
                    rate=np.mean([s['discovery'] for s in xs]) if xs and arm=='cwm' else ''))
    for name,table in [('means',means),('mechanisms',counts),('budget',budgets),('challenge',hard)]:
        write(out/(name+'.csv'),table)

if __name__=='__main__':
    base=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
    hit=seal(base)
    print('Sealed',hit,flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(chain.from_iterable(pool.map(evaluate,jobs(base))))
    assert seal(base)==hit and len(rows)==1760
    out.mkdir(exist_ok=False)
    write(out/'scores.csv',rows)
    report(rows,out)
    a,b=verify(True)
    (out/'inputs.json').write_text(json.dumps(dict(learner=a,worlds=b,predictions=hit,scorer=sha(Path(__file__))),indent=1))
    print('PASS',len(rows))

