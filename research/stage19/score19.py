"""Offline scorer. Consume the locked forecaster outputs, no writeback."""
from run19 import *
from freeze19 import sha,freeze
import csv,collections
from statistics import mean

def seal(root,group):
    paths=[root/p/(c+str(g))/f for _,p,c,g in jobs(root,group)
           for f in ['pred.npz','obs.npz','log.jsonl','memory.jsonl']]
    t=root/'forecasts.lock'
    return freeze(root,paths,t,not t.exists())
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(path,x):
    keys=list(dict.fromkeys(k for row in x for k in row))
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader();w.writerows(x)
def lines(path):
    return [json.loads(a) for a in path.read_text(encoding='utf8').splitlines()]
def win(a,*b):
    t=min(b)
    return int(a<=min(.9*t,t-.05))
def intervention(m,p,parent,fs,k,acts):
    if p['src']!=[0] or p['action']!=fs[k][0]:return 0
    changed={a for a,v in parent.parts().items() if v!=m.parts()[a]}
    if p['action']=='state':return int(changed=={'state'})
    if p['action']=='law':return int(bool(changed) and changed<={'time','link'})
    diff=np.flatnonzero(abs(fs[0][1](acts)-fs[k][1](acts)).max(0)>1.e-7)
    actual=np.flatnonzero((m.base.sensor!=parent.base.sensor).any(0))
    return int(changed=={'sensor'} and len(diff)==1 and np.array_equal(diff,actual))

def evaluate(job):
    root,pol,c,g=job;sid=c+str(g)
    path=root/pol/sid
    logs=lines(path/'log.jsonl')
    snap=lines(path/'memory.jsonl')
    seq=stream(c,g);seen=set();extra=pol in ('active','few')
    rows=[]
    with np.load(path/'pred.npz') as z,np.load(path/'obs.npz') as inp:
        assert len(seq)==len(logs)==len(snap)
        for k,(role,f) in enumerate(seq):
            d=logs[k];p=d['decision'];act=p['action'];src=p['src']
            m=Box.load(d['model'])
            assert m.key()==p['key'] and digest(snap[k])==d['after']
            obs=[inp[str(k)+key] for key in 'ruy']
            assert digest(obs)==d['checksum']
            r=dict(policy=pol,panel=c,stream=sid,visit=k,role=role,n=d['n'],cost=d['paid']/100,
                   reason=d['reason'],action=act,source=','.join(str(i) for i in src),
                   key=m.key(),op=p['op'],size=len(encode(snap[k])),lex=len(snap[k]['lex']))
            for h in [8,32]:
                t=test(c,g,k,h);y=f(t)
                pred=z[str(k)+'_cwm'+str(h)]
                np.testing.assert_allclose(pred,m.rollout(t)[:,-1],rtol=1e-10,atol=1e-9)
                r['cwm'+str(h)]=deviation(pred,y)
                if extra:
                    for arm in ('cold','either','no_new','no_reuse','no_cross','no_graph','minus','static','prev',
                                'matched','coverage','sysid','syscold','forget','cut','erase'):
                        r[arm+str(h)]=deviation(z[str(k)+'_'+arm+str(h)],y)
            if role=='pottery13':
                import arch
                pair=arch.pottery_pairs(g);gold=f(pair)[:,0]
                got=m.rollout(pair)[:,-1,0]
                r.update(pair_a=got[0],pair_b=got[1],true_a=gold[0],true_b=gold[1],
                         paired=int(np.array_equal(np.rint(got),gold)))
            rows.append(r)
            if not extra:continue
            prev=snap[k-1] if k else Agent().record()
            assert digest(prev)==d['before']
            opts=d['options'];v=r['cwm8']
            truth=f(test(c,g,k,8))
            errs=np.abs(z[str(k)+'_menu']-truth).mean((1,2))
            assert len(errs)==len(opts) and any(q['key']==p['key'] and abs(e-v)<1.e-8 for q,e in zip(opts,errs))
            novel=act in NEW and bool(p['shape']) and digest(p['shape']) not in seen
            seen.update(digest(q['shape']) for q in opts if q['shape'])
            recurring=bool(m.op and stateful(m.op))
            edges=sum(node['parent']>=0 for node in m.op.get('nodes',[])) if m.op else 0
            regs=sum(n['a']!=0 for n in m.op.get('nodes',[])) if m.op else 0
            useful=int(novel)*win(v,r['no_new8'],r['static8'])
            reuse=int(act=='reuse')
            if reuse:
                assert any([a['id']]==src and a['op']==m.op for a in prev['lex'])
            # The restricted-budget arm logs hypothetical choices while
            # requesting uniform inputs. Never count these as active actions.
            events=d['checks'] if pol=='active' else []
            direct=any(any(s['index']!=s['coverage_choice'] for s in a['gain']['steps']) for a in events)
            any_change=any(q['changed'] for q in events)
            switch=any(a['changed'] and any(s['index']!=s['coverage_choice'] for s in a['gain']['steps']) for a in events)
            early=int(bool(events) and d['n']<12)
            coordinated=int(k>0 and switch and early and act in NEW+EDITS+COMPOSE+('reuse',))
            retained=int(k>0 and direct and early and not any_change)
            matched=win(v,r['matched8'])
            targeted=win(v,r['matched8'],r['coverage8'])
            r.update(edited=int(act in EDITS),new=int(act in NEW),novel=int(novel),stateful=int(recurring),
                     edges=edges,registers=regs,useful=useful,confirmed=useful*int(recurring)*win(v,r['forget8']),
                     cross_node=int(edges>0)*win(v,r['cut8']),reuse=reuse,
                     reuse_win=reuse*win(v,r['no_reuse8'],r['cold8']),
                     active=int(bool(events)),specific=int(direct),early=early,changed=int(any_change),
                     targeted=targeted,random_win=matched,chain=coordinated,retain=retained,
                     chain_win=coordinated*matched*win(v,r['minus8']),
                     chain_both=coordinated*targeted*win(v,r['minus8']),
                     located=0,strict=0,local_win=0,restored=0,available=0,cross=0,cross_win=0,
                     joined=0,join_win=0,eligible=0,solved=0,from_c=0,from_c_win=0)
            if c=='h':continue
            if role in EDITS:
                a=Box.load(logs[0]['model'])
                r['base']=deviation(a.rollout(test(c,g,k,8))[:,-1],truth)
                r['located']=intervention(m,p,a,seq,k,obs[1])
                r['strict']=r['located']*win(v,r['base'])
                r['local_win']=r['strict']*win(v,r['cold8'])
            if role=='joint':
                # Case.menu records the source of the initial state first.
                # EDITS is a membership list and has the opposite order.
                ids=[0]+[next(i for i,w in enumerate(rows) if w['role']==t)
                         for t in ('state','sensor','law')]
                if act=='join' and src==ids and all(rows[i]['located'] for i in ids[1:]):
                    for key,i in zip(['state','sensor','time','link','drive','op','coeff'],[ids[1],ids[2],ids[3],ids[3],0,0,0]):
                        assert m.parts()[key]==Box.load(logs[i]['model']).parts()[key]
                    r['joined']=1;r['join_win']=win(v,r['cold8'],r['no_cross8'],r['either8'])
            if role=='return':r['restored']=int(act=='keep' and src==[g%2] and p['key']==logs[g%2]['decision']['key'])
            if role=='relative':
                r['from_c']=int(act=='reuse' and src==[6])
                r['from_c_win']=r['from_c']*r['reuse_win']
            if role=='cross':
                old={a['id']:Box.load(a['carrier']) for a in prev['rows']}
                for q,e in zip(opts,errs):
                    if q['action']=='swap' and q['src']==[0,1]:
                        a,b=old[0],old[1]
                        mix=Box(replace(a.base,drive=b.base.drive,link=b.base.link))
                        assert mix.key()==q['key']
                        r['available']=1;r['right_err']=float(e)
                r['cross']=int(act=='swap' and src==[0,1])
                r['cross_win']=r['cross']*win(v,r['cold8'],r['no_cross8'],r['either8'])
            if role=='C':
                line=.20*max(.1,float(np.sqrt(np.mean((truth-truth.mean(0))**2))))
                old=min(e for e,q in zip(errs,opts) if q['action'] not in ('graph','table'))
                new=[e for e,q in zip(errs,opts) if q['action'] in ('graph','table')]
                eligible=int(old>line)
                r.update(old=old,best_new=min(new) if new else '',threshold=line,eligible=eligible,
                         oracle=int(bool(new) and min(new)<=line),
                         solved=int(eligible and novel and act=='graph' and recurring and win(v,old) and v<=line))
    return rows

def primary(rows):
    cases=[('active',arm,'8') for arm in ('random','matched','coverage','static','prev','either','sysid','fixed')]
    cases+=[('active','fixed','32'),('active','fixed','cost'),('few','cold','8'),('few','either','8')]
    indices=np.random.default_rng(198233).integers(0,8,(20000,4,8))+8*np.arange(4)[None,:,None]
    output=[]
    for method,ref,h in cases:
        def values(mode,arm):
            out=collections.defaultdict(list)
            for r in rows:
                if r['policy']==mode and (method!='few' or int(r['visit'])>=2):
                    out[r['stream']].append(float(r['cost' if h=='cost' else arm+h]))
            assert len(out)==32
            return np.array([mean(out[i]) for i in sorted(out)])
        a=values(method,'cwm')
        b=values(ref,'cwm') if ref in POLICIES else values(method,ref)
        d=a-b;sim=d[indices].mean((1,2))
        lo,hi=np.quantile(sim,[.025/12,1-.025/12])
        output.append(dict(policy=method,ref=ref,h=h,cwm=a.mean(),base=b.mean(),delta=d.mean(),lo=lo,hi=hi,
                       wins=int(sum(d< -1e-10)),ties=int(sum(abs(d)<=1e-10)),loss=int(sum(d>1e-10))))
    return output

def report(rows,out,kind):
    if kind=='new':write(out/'primary.csv',primary(rows))
    means=[];counts=[];chains=[]
    fields='new novel useful stateful confirmed cross_node reuse reuse_win active specific early changed targeted random_win chain chain_win chain_both retain located strict local_win restored available cross cross_win joined join_win eligible solved from_c from_c_win'.split()
    for pol in POLICIES:
        subset=[r for r in rows if r['policy']==pol]
        for spec in ['all','post',*sorted(set(r['role'] for r in subset)),*sorted(set(r['panel'] for r in subset))]:
            xs=[r for r in subset if spec=='all' or (spec=='post' and int(r['visit'])>=2) or spec in (r['role'],r['panel'])]
            if not xs:continue
            key=dict(policy=pol,scope=spec,n=len(xs))
            cols=['n','cost','size','lex']+[k for k in xs[0] if k.endswith(('8','32'))]
            means.append(dict(**key,**{('traces' if k=='n' else k):mean(float(r[k]) for r in xs) for k in cols}))
            if pol in ('active','few'):
                counts.append(dict(**key,**{k:sum(int(r[k]) for r in xs) for k in fields}))
        if pol in ('active','few') and kind=='new':
            for sid in sorted(set(r['stream'] for r in subset)):
                v=[r for r in subset if r['stream']==sid]
                counts1={key:sum(int(z[key]) for z in v) for key in fields}
                base=['specific','early','new','stateful','located','restored','reuse']
                success=['targeted','early','confirmed','local_win','restored','reuse_win','cross_win']
                chains.append(dict(policy=pol,stream=sid,execution=int(all(counts1[t] for t in base)),
                          strict_intersection=int(all(counts1[t] for t in success)),**counts1))
    write(out/'means.csv',means);write(out/'counts.csv',counts)
    if chains:write(out/'streams.csv',chains)
if __name__=='__main__':
    root=Path(sys.argv[1]).resolve();kind=sys.argv[2];out=Path(sys.argv[3]).resolve()
    assert kind in ('history','new')
    lock=verify(kind=='new');pred=seal(root,kind)
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows=[r for z in pool.map(evaluate,jobs(root,kind)) for r in z]
    assert seal(root,kind)==pred
    out.mkdir(exist_ok=False,parents=True)
    write(out/'scores.csv',rows)
    report(rows,out,kind)
    (out/'inputs.json').write_text(json.dumps(dict(locks=lock,predictions=pred,scorer=sha(Path(__file__))),indent=1))
    print('PASS',kind,len(rows),pred)

