"""Independent score and artifact audit, after the benchmark was sealed.

Run python -B inspect13.py. Does not train the GRU or recreate its predictions.
Reruns the sealed active sampler, verifies the query hash, and reconstructs
scores using saved GRU predictions. Events are summarized, not simulated.
The only output file is results/diagnostic.csv, a descriptive audit.
"""
import csv, hashlib, itertools, json, math, os, random
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
import discover as dc

P=Path(__file__).resolve().parent
R=P/'results'
ACT=range(5)
def read(name):
    with (R/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def check(row,**values):
    for k,v in values.items():
        if str(v)!=str(row[k]):
            assert math.isclose(float(row[k]),float(v),abs_tol=1e-11,rel_tol=1e-12),(k,row[k],v)
def same(a,b):
    assert json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)
def verify_lock():
    assert __debug__, 'Do not use python -O'
    for fn in ['seal.json','exam.json']:
        for file,h in json.loads((P/fn).read_text('utf8')).items():
            assert hashlib.sha256((P/file).read_bytes()).hexdigest()==h,file
def walk(go,out,w,s=0):
    y=0
    for a in w:
        y,s=out[s][a],go[s][a]
    return s,y
def node(t,x):
    if t[0]=='const':return t[1]
    if t[0]=='get':return x[t[1]]
    assert t[0]=='if'
    return node(t[3] if x[t[1]]==t[2] else t[4],x)
def sim(p,w,state=None,drop=None):
    r=tuple(p['start']) if state is None else state
    y=0
    for a in w:
        x=(a,)+r
        y=node(p['readout'],x)
        r=tuple(node(t,x) if j!=drop else p['start'][j] for j,t in enumerate(p['updates']))
    return r,y
def shortest(go,out,i,j):
    """Shortest suffix distinguishing two true states by endpoint response."""
    queue=deque([(i,j,())]);seen={(i,j)}
    while queue:
        s,t,w=queue.popleft()
        for a in ACT:
            if out[s][a]!=out[t][a]:return w+(a,)
            u,v=go[s][a],go[t][a]
            if u!=v and (u,v) not in seen:
                seen.add((u,v));queue.append((u,v,w+(a,)))
    return None
def audit_states(p,go,out,row):
    # Count behavioral classes only once. One representative history per
    # class, first reached by breadth-first traversal and then action order.
    paths={0:()}; fringe=deque([0])
    while fringe:
        s=fringe.popleft()
        for a in ACT:
            t=go[s][a]
            if t not in paths:
                paths[t]=paths[s]+(a,);fringe.append(t)
    classes={};reps=[]
    for i in paths:
        rep=next((j for j in reps if shortest(go,out,i,j) is None),i)
        if rep==i:reps.append(i)
        classes[i]=rep
    hidden=separated=correct=deepest=0
    for i,j in itertools.combinations(reps,2):
        t=shortest(go,out,i,j)
        deepest=max(deepest,len(t))
        if len(t)<2:continue
        hidden+=1
        s1,s2=[sim(p,paths[s])[0] for s in (i,j)]
        separated+=int(s1!=s2)
        correct+=int(all(sim(p,paths[s]+t)[1]==walk(go,out,t,s)[1] for s in (i,j)))
    # Traverse the product to independently check every reachable transition.
    start=(0,tuple(p['start']))
    seen={start:()};q=deque([start]);bad='';n=Counter()
    while q:
        s,r=q.popleft()
        for a in ACT:
            t=go[s][a]
            v,y=sim(p,(a,),r)
            if not bad and y!=out[s][a]:bad=''.join(map(str,seen[s,r]+(a,)))
            hold=classes[t]==classes[s]
            key='hold' if hold else 'update'
            n[key]+=1;n[key+'_correct']+=int(hold==(r==v))
            if (t,v) not in seen:
                seen[t,v]=seen[s,r]+(a,);q.append((t,v))
    check(row,reachable=len(reps),encoded=len({r for _,r in seen}),edges=5*len(seen),
          exact=int(not bad),first_bad=bad,hold=n['hold'],hold_correct=n['hold_correct'],
          update=n['update'],update_correct=n['update_correct'])
    return dict(behavior_classes=len(reps),one_step_hidden=hidden,hidden_separated=separated,
                hidden_witness_correct=correct,longest_shortest_witness=deepest)

def audit_case(item,row):
    from exam import make
    g,k=item['group'],item['family'];seed=130701+g*50+k
    go,out=make(g,k)
    p=item['program'];export=dc.Program(**p)
    assert item['id']==export.address()==row['program_id']
    check(row,group=g,family=k,variables=len(p['start']),max_depth=max(map(len,p['probes']),default=0))
    def sampler(variant,limit):
        noise=random.Random(seed+300)
        def observe(w):return walk(go,out,w)[1]+noise.gauss(0,.055)
        return dc.learn(observe,seed,limit,variant=variant)
    h,ts,history,log=sampler('adaptive',768)
    same(item['graph'],h.export());same(item['tests'],ts);same(history,item['history'])
    same(dc.compile_graph(h,ts).export(),p)
    assert hashlib.sha256(json.dumps(list(log.items())).encode()).hexdigest()==item['measurement_sha']
    check(row,queries=len(log),actions=sum(map(len,log)),extra_tests=max(0,len(ts)-5))
    action_counts={'program_actions':sum(map(len,log))}
    models={}
    for arm in ('one','two','rich'):
        model,used,hist,queries=sampler('one' if arm=='one' else 'two',4096 if arm=='rich' else 768)
        models[arm]=model
        check(row,**{arm+'_paid':len(queries)})
        action_counts[arm+'_actions']=sum(map(len,queries))
        if arm=='two':
            action_counts['two_fallback']=int(not hist)
            if not hist:
                assert len(queries)==768 and len(used)==5
                same(models['one'].export(),model.export())
    rng=random.Random(seed+641500)
    words=[tuple(rng.choices(ACT,k=n)) for n in (48,96) for _ in range(128)]
    assert not set(words)&set(log)
    truth=[walk(go,out,w)[1] for w in words]
    def error(y):
        assert len(y)==len(truth)
        return sum(v!=t for v,t in zip(y,truth))/len(y)
    suffix=defaultdict(Counter)
    for w,y in log.items():
        for j in range(1,min(len(w),8)+1):suffix[w[-j:]][y]+=1
    def backoff(w):
        key=next(w[-j:] for j in range(8,0,-1) if w[-j:] in suffix)
        return max(suffix[key],key=suffix[key].get)
    learned=[sim(p,w)[1] for w in words]
    assert learned==export.predict(words)==h.predict(words)
    scores={k:error(m.predict(words)) for k,m in models.items()}
    scores.update(program=error(learned),graph=error(learned),suffix=error(list(map(backoff,words))),
                  gru=error(item['neural_prediction']),erased=error([sim(p,w[-1:])[1] for w in words]))
    check(row,**scores)
    frozen=[error([sim(p,w,drop=j)[1] for w in words]) for j in range(len(p['start']))]
    same(frozen,item['freeze_errors'])
    check(row,freeze_worse=sum(v>scores['program'] for v in frozen))
    assert row['swaps']==row['correct_pairs']  # redundant when continuation is identical
    if item['twin'] is not None:
        t=item['twin']
        for i,w in enumerate([t['left'],t['right']]):
            assert walk(go,out,w+t['suffix'])[1]==t['truth'][i]
            assert sim(p,w+t['suffix'])[1]==t['pred'][i]
            assert list(sim(p,w)[0])==t['states'][i]
    states=audit_states(p,go,out,row)
    return dict(group=g,family=k,**states,**action_counts,variables=len(frozen),
                freeze_worse=int(row['freeze_worse']),freeze_errors=json.dumps(frozen),**scores)

def paired(a,b,n,seed):
    a=np.asarray(a);b=np.asarray(b)
    draws=np.random.default_rng(seed).integers(16,size=(20000,16))
    d=a-b;lo,hi=np.quantile(d[draws].mean(axis=1),[.025/n,1-.025/n])
    return dict(left=a.mean(),right=b.mean(),delta=d.mean(),lo=lo,hi=hi,better=int(hi<0))
def audit_summaries(d):
    def vec(key):
        return [np.mean([r[key] for r in d if r['group']==g and r['family']<3]) for g in range(16)]
    primary=read('primary')
    assert len(primary)==4 and {r['against'] for r in primary}=={'one','two','gru','suffix'}
    for r in primary:check(r,**paired(vec('program'),vec(r['against']),4,13230))
    ev=read('events');assert len(ev)==16*120*2*4
    cells=defaultdict(dict);ids=defaultdict(set)
    for r in ev:
        key=r['scheme'],r['method'],int(r['group'])
        j=int(r['round']);ids[key[0],key[2],j].add(r['device'])
        assert j not in cells[key] and 0<=j<120 and 0<=int(r['size'])<=3
        assert int(r['hit'])==(int(r['calls'])==40)
        if r['method']=='empty':assert r['size']==r['hit']=='0'
        cells[key][j]=r
    assert len(cells)==128 and all(len(v)==120 for v in cells.values())
    assert len(ids)==3840 and all(len(v)==1 for v in ids.values())
    def seq(s,m,k):
        return [np.mean([float(r[k]) for r in cells[s,m,g].values()]) for g in range(16)]
    costs=read('costs');value=read('value')
    assert len(costs)==8 and len(value)==6
    for r in costs:
        check(r,**{k:np.mean(seq(r['scheme'],r['method'],k)) for k in ['calls','actions','hit','error']})
    for r in value:
        s,m=r['scheme'],r['against']
        q=paired(seq(s,'value','calls'),seq(s,m,'calls'),6,131001)
        diff=np.mean(seq(s,'value','error'))-np.mean(seq(s,m,'error'))
        check(r,**q,extra_error=diff,useful=int(q['better'] and diff<=.01))

def main():
    verify_lock()
    cases=read('cases')
    items=json.loads((R/'programs.json').read_text('utf8'))
    assert len(items)==len(cases)==64
    assert {(r['group'],r['family']) for r in items}==set(itertools.product(range(16),range(4)))
    d=[audit_case(p,r) for p,r in zip(items,cases)]
    audit_summaries(d)
    path=R/'diagnostic.csv'
    if path.exists():
        prev=read('diagnostic')
        assert len(prev)==len(d)
        for a,b in zip(prev,d):check(a,**b)
    else:
        with path.open('x',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(d[0]));writer.writeheader();writer.writerows(d)
    print('Verified 64 saved programs, main scores and 15360 event rows. GRU uses archived predictions.')
    for family in (0,1,2,3,None):
        q=[r for r in d if (r['family']==family if family is not None else r['family']<3)]
        keys=['one_step_hidden','hidden_separated','hidden_witness_correct','two_fallback','variables','freeze_worse']
        print(family,'totals',*[sum(r[k] for r in q) for k in keys],
              'mean actions (program/one/two/rich)',*[round(sum(r[s+'_actions'] for r in q)/len(q),2)
                                                     for s in ['program','one','two','rich']])
if __name__=='__main__':main()
