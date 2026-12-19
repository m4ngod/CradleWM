"""Evaluation only. These functions have access to the simulator AFTER fitting."""
from discover import *
from collections import Counter
from itertools import combinations

def partition(m):
    n=len(m.go); z=[0]*n
    while True:
        keys=[(tuple(m.out[i]),tuple(z[q] for q in m.go[i])) for i in range(n)]
        k={e:i for i,e in enumerate(dict.fromkeys(keys))}
        x=[k[e] for e in keys]
        if z==x:return z
        z=x
def audit(m,p):
    z=partition(m)
    origin=(0,tuple(p.start))
    pairs=[origin];seen={origin:()}
    miss=None;hold=write=hc=wc=0
    for i,u in pairs:
        for a in A:
            j=m.go[i][a]
            v,y=p.step(u,a)
            word=seen[i,u]+(a,)
            if y!=m.out[i][a] and miss is None:miss=word
            if z[i]==z[j]:hold+=1;hc+=int(u==v)
            else:write+=1;wc+=int(u!=v)
            if (j,v) not in seen:
                seen[j,v]=word
                pairs.append((j,v))
    return dict(exact=int(miss is None),first_bad=''.join(map(str,miss or ())),reachable=len({z[i] for i,u in pairs}),
                encoded=len({u for i,u in pairs}),edges=len(pairs)*5,hold=hold,update=write,
                hold_correct=hc,update_correct=wc)

def examples(m):
    # For every reachable pair of distinct future behaviors, try a length-eight common history.
    paths={0:()};states=[0]
    for i in states:
        for a in A:
            j=m.go[i][a]
            if j not in paths:states.append(j);paths[j]=paths[i]+(a,)
    z=partition(m);reps={};out=[]
    for i in states:reps.setdefault(z[i],i)
    for i,j in combinations(reps.values(),2):
        frontier={(i,j):()}
        for _ in range(7):
            nexts={}
            for (s,t),w in frontier.items():
                for a in A:
                    v,u=m.go[s][a],m.go[t][a]
                    if z[v]!=z[u]:nexts.setdefault((v,u),w+(a,))
            frontier=nexts
        options=[q+(a,) for (s,t),q in frontier.items() for a in A if m.out[s][a]!=m.out[t][a]]
        if options:out.append((paths[i],paths[j],options[0]))
    return out
def twin_check(m,p):
    matches=swaps=0;example=None
    pairs=examples(m)
    for left,right,suffix in pairs:
        y=m.run(left+suffix)[1];z=m.run(right+suffix)[1]
        assert y!=z and len(suffix)==8
        l=p.run(left)[0];r=p.run(right)[0]
        a=p.run(suffix,l)[1];b=p.run(suffix,r)[1]
        matches+=int((a,b)==(y,z))
        # Swap the saved vectors, hold the continuation fixed.
        swaps+=int((p.run(suffix,r)[1],p.run(suffix,l)[1])==(z,y))
        if example is None:example=dict(left=left,right=right,suffix=suffix,truth=[y,z],states=[l,r],pred=[a,b])
    return len(pairs),matches,swaps,example
def freeze(p,words,j):
    out=[]
    for w in words:
        m=tuple(p.start)
        for a in w:
            v,y=p.step(m,a)
            m=v[:j]+(p.start[j],)+v[j+1:]
        out.append(y)
    return out
def suffix_backoff(log,words):
    tables={}
    for w,y in log.items():
        for length in range(1,min(8,len(w))+1):
            tables.setdefault(w[-length:],Counter())[y]+=1
    return [next(tables[w[-i:]].most_common(1)[0][0] for i in range(8,0,-1) if w[-i:] in tables) for w in words]
def error(a,b):
    assert len(a)==len(b) and len(a)
    return sum(x!=y for x,y in zip(a,b))/len(a)

