"""A measurement-driven extension of the CWM language. No world, seed map or oracle import.
Discrete reset instruments with a known quantizer. Uses active Mealy identification
with predictive tests, counterexample refinement, and compilation to guarded register updates.
"""
from dataclasses import dataclass,asdict
from itertools import product
import random, json, hashlib

A=tuple(range(5))
ONE=[(a,) for a in A]
class Limit(Exception):pass

@dataclass
class Machine:
    go:list
    out:list
    paths:list
    def run(self,word,state=0):
        value=0
        for a in word:
            value=self.out[state][a]
            state=self.go[state][a]
        return state,value
    def predict(self,words):
        return [self.run(w)[1] for w in words]
    def export(self):return asdict(self)

def label(y):
    return max(-2,min(2,round(float(y))))
class Lab:
    def __init__(self,observe,budget):
        self.observe=observe
        self.budget=budget
        self.log={}
    def __call__(self,w):
        if w not in self.log:
            if len(self.log)>=self.budget:raise Limit
            if not w or len(w)>48 or any(i not in A for i in w):raise ValueError('invalid experiment')
            self.log[w]=label(self.observe(w))
        return self.log[w]
    def __len__(self):return len(self.log)

def construct(lab,tests,max_states=24):
    """Build the action graph. Two pasts can share storage if all current probes agree."""
    def signature(w):return tuple(lab(w+t) for t in tests)
    paths=[()]; go=[];out=[]; index={signature(()):0}
    for p in paths:
        edges=[];ans=[]
        for a in A:
            w=p+(a,)
            ans.append(lab(w))
            s=signature(w)
            if s not in index:
                if len(paths)>=max_states:raise Limit
                index[s]=len(paths);paths.append(w)
            edges.append(index[s])
        go.append(edges);out.append(ans)
    return Machine(go,out,paths)

def split(lab,G,w):
    # Find the earliest disagreement scanning from the END. If replacing a prefix
    # with its representative changes the final response, the suffix is a new test.
    q=0;path=[q]
    for a in w:
        q=G.go[q][a];path.append(q)
    for i in range(len(w)-2,-1,-1):
        suffix=w[i+1:]
        if lab(G.paths[path[i]]+(w[i],)+suffix)!=lab(G.paths[path[i+1]]+suffix):
            return suffix
    raise AssertionError('Missing witness')

def learn(observe,seed,budget=768,variant='adaptive',confirm=None):
    """Only the callback returns observations. A query means one reset, one sequence, one endpoint."""
    rng=random.Random(int(seed))
    lab=Lab(observe,budget)
    h=Machine([[0]*len(A)],[[lab(t) for t in ONE]],[()])
    tests=ONE[:]
    history=[];used=[];best=h
    if variant=='two':
        best=construct(lab,ONE)
        used=ONE[:]
        tests+=list(product(A,repeat=2))
    # Candidate differences can require many actions. On exhaustion keep the last complete graph.
    try:
        while True:
            h=construct(lab,tests)
            used=tests[:];best=h
            history.append(dict(spent=len(lab),states=len(h.go),tests=len(tests)))
            if variant in ('one','two'):break
            start=len(lab)
            while True:
                bad=next((w for w,y in lab.log.items() if h.run(w)[1]!=y and len(w)<=20),None)
                if bad is not None:break
                if len(lab)>=lab.budget or (confirm is not None and len(lab)-start>=confirm):raise Limit
                p=rng.choice(h.paths)
                n=rng.randint(2, min(16,max(2,20-len(p))))
                w=(p+tuple(rng.choices(A,k=n)))[:20]
                lab(w)
                if h.run(w)[1]!=lab.log[w]:
                    bad=w;break
            t=split(lab,h,bad)
            assert t not in tests
            tests.append(t)
            history[-1].update(error=bad,added=t)
    except Limit:pass
    return best,used,history,lab.log

def minimal_columns(h,tests):
    # The learned graph can be incomplete; augment its observable coordinates if needed.
    todo=list(dict.fromkeys([tuple(t) for t in tests]+ONE))
    n=len(h.go)
    def code(t):return tuple(h.run(t,i)[1] for i in range(n))
    vals={t:code(t) for t in todo}
    while True:
        rows=[tuple(col[i] for col in vals.values()) for i in range(n)]
        if len(set(rows))==n:break
        more=[]
        for t in list(vals):
            for a in A:
                nt=(a,)+t
                v=code(nt)
                if any(rows[i]==rows[j] and v[i]!=v[j] for i in range(n) for j in range(i)):more.append((nt,v))
        if not more:break
        vals.update(more)
    pairs={(i,j) for i in range(n) for j in range(i) if rows[i]!=rows[j]}
    covers={t:{(i,j) for i,j in pairs if v[i]!=v[j]} for t,v in vals.items()}
    keep=[];uncovered=set(pairs)
    while uncovered:
        t=max(covers,key=lambda k:(len(uncovered & covers[k]),-len(k)))
        keep.append(t);uncovered-=covers[t]
    for t in keep[:]:
        if set().union(*(covers[k] for k in keep if k!=t))==pairs:keep.remove(t)
    return keep,[tuple(vals[t][i] for t in keep) for i in range(n)]

def induce(rows,target):
    """Emit a decision program for a register or readout. Test any input for equality,
    copy any available register or emit a constant. No named device templates."""
    def build(ix):
        if target>0 and all(rows[i][0][target]==rows[i][1] for i in ix):return ['get',target]
        s={rows[i][1] for i in ix}
        if len(s)==1:return ['const',next(iter(s))]
        for j in range(1,len(rows[0][0])):
            if all(rows[i][0][j]==rows[i][1] for i in ix):return ['get',j]
        def risk(a):
            counts={}
            for i in a:counts[rows[i][1]]=counts.get(rows[i][1],0)+1
            return len(a)-sum(v*v for v in counts.values())/len(a)
        opts=[]
        for j in range(len(rows[0][0])):
            for v in sorted({rows[i][0][j] for i in ix}):
                l=[i for i in ix if rows[i][0][j]==v]
                if len(l)==len(ix):continue
                r=[i for i in ix if rows[i][0][j]!=v]
                opts.append((risk(l)+risk(r),abs(len(l)-len(r)),j,v,l,r))
        if not opts:raise ValueError('Collapsed distinguishable outputs')
        _,_,j,v,l,r=min(opts)
        p=build(l);q=build(r)
        return p if p==q else ['if',j,v,p,q]
    return build(list(range(len(rows))))

def evaluate(node,x):
    while node[0]=='if':node=node[3] if x[node[1]]==node[2] else node[4]
    return x[node[1]] if node[0]=='get' else node[1]
@dataclass
class Program:
    probes:list
    start:list
    updates:list
    readout:list
    def step(self,m,a):
        x=(a,*m)
        return tuple(evaluate(t,x) for t in self.updates),evaluate(self.readout,x)
    def run(self,w,m=None):
        m=tuple(self.start if m is None else m)
        y=0
        for a in w:m,y=self.step(m,a)
        return m,y
    def export(self):return asdict(self)
    def address(self):
        return hashlib.sha256(json.dumps(self.export(),sort_keys=True).encode()).hexdigest()
    def predict(self,words):return [self.run(w)[1] for w in words]

def compile_graph(h,tests):
    probes,codes=minimal_columns(h,tests)
    obs=[];new=[[] for t in probes]
    for i,m in enumerate(codes):
        for a in A:
            x=(a,*m)
            obs.append((x,h.out[i][a]))
            for j,t in enumerate(probes):new[j].append((x,codes[h.go[i][a]][j]))
    prog=Program([list(t) for t in probes],list(codes[0]),[induce(col,k+1) for k,col in enumerate(new)],induce(obs,0))
    for i,m in enumerate(codes):
        for a in A:
            assert prog.step(m,a)==(codes[h.go[i][a]],h.out[i][a])
    return prog


