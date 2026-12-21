"""Exploratory diagnostics on existing results. Reports conditional estimates, not new primary tests."""
from attribution import *
from collections import Counter
out=D/'results'
def files(s,f,policy):
    return [x for x in read(D.parent/f'stage{s}/results'/f) if x['policy']==policy]
def budgets():
    shortlist=files(16,'shortlist.csv','adaptive')
    seq=[]
    for s,p in enumerate(('adaptive','adaptive','full','active'),16):
        R=files(s,'new/scores.csv' if s==19 else 'scores.csv',p)
        for r in R:
            if r['visit']!='6':continue
            if s==16:
                a=min(float(z['mae']) for z in shortlist if z['stream']==r['stream'])
                b,t=float(r['best_menu8']),.2*float(r['scale'])
                ok=int(r['novel_success'])
            else:
                a,b,t=map(float,(r.get('best_new',r.get('new_best')),r.get('old',r.get('old_best')),r.get('threshold',r.get('line'))))
                ok=int(r['solved' if s==19 else 'discovery'])
            assert int(r.get('eligible',r.get('qualified')))==int(b>t)
            seq.append(dict(stage=s,policy=p,stream=r['stream'],old=b,best_new=a,threshold=t,deployed=r.get('cwm8',r.get('value8')),
                        prior_fail=int(b>t),better=int(a<b),margin=strict(a,b),accurate=int(a<=t),ratio=a/t,discovered=ok))
        v=[x for x in seq if x['stage']==s]
        assert len(v)==32
        print(s,[sum(q[k] for q in v) for k in ('prior_fail','better','margin','accurate','discovered')],min(q['ratio'] for q in v))
    write(out/'hard.csv',seq)
    groups=[]
    assert len(R)==352
    expected={x['stream']:x for x in files(19,'new/streams.csv','active')}
    for fields,label in [('specific early new stateful located restored reuse','execution'),('targeted early confirmed local_win restored reuse_win cross_win','strict_intersection')]:
        fields=fields.split()
        yes=Counter()
        for s in sorted(expected):
            hit={k:int(any(x['stream']==s and int(x[k]) for x in R)) for k in fields}
            assert int(expected[s][label])==int(all(hit.values()))
            for k in fields:assert hit[k]==int(int(expected[s][k])>0)
            groups.append(dict(stream=s,group=label,total=sum(hit.values()),success=int(all(hit.values())),**hit))
            yes.update(hit)
        print(label,yes,sum(x['success'] for x in groups if x['group']==label),max(x['total'] for x in groups if x['group']==label))
    print('visits',[(k,sum(int(x[k]) for x in R)) for k in ['available','cross','reuse','reuse_win','cross_win']])
    write(out/'loop.csv',groups)

def old():
    raw=read(ROOT/'results/main/scores.csv')
    ref={(x['stream'],x['role']):x for x in raw if x['condition']=='three'}
    rr=read(out/'replay.csv')
    cases=[]
    for x in rr:
        row=ref[x['stream'],x['role']]
        c,g=x['stream']
        g=int(g)
        k=int(row['visit'])
        schedule=[q[0] for q in curriculum(c,g)]
        log=json.loads((ROOT/'evidence'/'three'/x['stream']/'log.jsonl').read_text('utf8').splitlines()[k])
        z=[v for v in log['menu'] if v['name'] in PAIR]
        v0=min((v for v in log['menu'] if v['name'] in BASE),key=lambda v:v['risk'])
        v1=min(z,key=lambda v:v['risk'])
        use=v1['risk']<.96*v0['risk']-.002
        ra,dr=[identity(schedule[i],g) for i in v1['src']]
        assert int(row['used'])<=int(use)
        correct=bool(use and int(row['mix']) and ra[0]==row['role'][0] and dr[1]==row['role'][1])
        cases.append(dict(stream=x['stream'],role=x['role'],mix=x['mix'],used1=int(use),correct1=int(correct),used2=int(row['used']),correct2=int(row['correct'])))
    write(out/'pair_counts.csv',cases)
    grid=[]
    diffs=[]
    ids=[c+str(j) for c in 'efgh' for j in range(8)]
    samples=sd(216875).integers(0,8,(20000,4,8))+8*np.arange(4)[None,:,None]
    for group in ['1','0','all']:
        xs=[x for x in rr if group in (x['mix'],'all')]
        z=[x for x in cases if group in (x['mix'],'all')]
        print('group',group,'pair counts',len(z),[sum(x[a] for x in z) for a in ('used1','correct1','used2','correct2')])
        for h in ('8','32'):
            d={}
            for k in ['stage19','legacy','single','paironly','cwm','generic','other','fullonly','linearonly','slotsgeneric','slotsingle','slotfull','direct','rewire','withbridge','genwire','basis']:
                d[k]=np.array([mean(float(x[k+h]) for x in xs if x['stream']==i) for i in ids])
            grid.append(dict(mix=group,h=h,n=len(xs),**{k:x.mean() for k,x in d.items()}))
            L,S,P,F=d['legacy'],d['single'],d['paironly'],d['cwm']
            impact=dict(start=L-d['stage19'],add_single_first=S-L,add_single_last=F-P,add_pairs_first=P-L,
                       add_pairs_last=F-S,interaction=F-P-S+L,average_single=(S-L+F-P)/2,average_pair=(P-L+F-S)/2,
                       pair_5=d['slotfull']-d['slotsingle'],generic=d['generic']-L,add_bridge_last=F-d['rewire'],
                       add_bridge_first=d['withbridge']-d['direct'])
            for name,delta in impact.items():
                lo,hi=np.quantile(delta[samples].mean((1,2)),[.025,.975])
                diffs.append(dict(mix=group,h=h,contrast=name,diff=delta.mean(),exploratory_lo=lo,exploratory_hi=hi))
    write(out/'factorial.csv',grid)
    write(out/'differences.csv',diffs)
    stress=read(ROOT/'results/stress.csv')
    s=[]
    for rep in ('three','replica','six',*map(str,range(8))):
        h='8' if rep in ('three','replica','six') else ''
        group=[x for x in (raw if h else stress) if x.get('condition',x.get('repeat'))==rep and x['mix']=='1']
        assert len(group)==64
        for v in ('all','fgh','e','f','g','h'):
            sel=[x for x in group if v=='all' or x['stream'][0] in v]
            stats={a:mean(float(x[a+h]) for x in sel) for a in ['single','rewire','cwm']}
            s.append(dict(rep=rep,scope=v,n=len(sel),**stats,gain=1-stats['cwm']/stats['single'],correct=sum(int(x['correct']) for x in sel),
                    strict=sum(int(x['strict']) for x in sel),extra=sum(int(x['strict'])*strict(float(x['cwm'+h]),float(x['rewire'+h])) for x in sel)))
    write(out/'original_panels.csv',s)
    hits=Counter((r['stream'],r['role']) for r in stress if int(r['strict']))
    assert sum(hits.values())==28 and len(hits)==20 and max(hits.values())==3
    print('strict over stress',hits)
    print('original vs replication',[(x['condition'],x['stream'],x['role'],x['single8'],x['cwm8']) for x in raw if x['strict']=='1' or int(ref[x['stream'],x['role']]['strict'])])
if __name__=='__main__':
    budgets()
    old()
