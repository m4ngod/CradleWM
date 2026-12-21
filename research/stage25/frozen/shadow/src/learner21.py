"""Observation-only online learner, independent of the stream harness and the evaluator."""
from induce import *
from partition import split
from axes import infer
import cwm19 as old

def mae(x,y):return float(abs(x-y).mean())
def risk(x,y):return .58*mae(x,y)+.42*mae(x[:,-1],y[:,-1])
STYLES=('base','mode','lag','mix','energy')
def family(r,u,y):
    nodes=grow(r,u,y)
    axis=infer(r,u,y)
    return {'short':nodes[:1],'two':nodes[:2],'deep':nodes,'axes':axis,'split':split(r,u,y,nodes)}
def models(r,u,y,graphs):
    out={}
    for name,nodes in graphs.items():
        for style in (('mode','base') if name=='split' else STYLES):
            out[name+'/'+style]=fit(r,u,y,nodes,style)
    return out
def lookup(items):
    return min(items,key=lambda v:v.value)
@dataclass
class Choice:
    action:str
    name:str
    src:int
    m:object
    value:float
    def data(self):
        return dict(action=self.action,name=self.name,src=self.src,score=self.value)
    def rollout(self,u):return self.m.rollout(u)

def learn(r,u,y,controller,library):
    # The old learner competes on exactly these paths. No old learner is given
    # a new graph, and the outer scaffold never modifies its state.
    w,menu,_=controller.update(old.Case(r,u,y))
    legacy=Choice('legacy',w.action,-1,w.m,w.score)
    proposals=[legacy]
    n=len(u)
    errors={}
    graphs=family(r,u,y)
    for i,nodes in library:graphs['reuse'+str(i)]=nodes
    for fold in range(3):
        hold=np.arange(n)%3==fold
        take=~hold
        subset=family(r,u[take],y[take])
        subset.update({k:v for k,v in graphs.items() if k.startswith('reuse')})
        for k,m in models(r,u[take],y[take],subset).items():
            e=risk(m.rollout(u[hold]),y[hold])
            errors[k]=errors.get(k,0.)+float(e)*hold.sum()/n
    for k,m in models(r,u,y,graphs).items():
        stem=k.split('/')[0]
        saved=stem.startswith('reuse')
        fee=.004 if saved else .012+.002*len(m.nodes)
        proposals.append(Choice('reuse' if saved else 'create',k,int(stem[5:]) if saved else -1,
                                m,float(errors[k]+fee)))
    return proposals,menu,graphs

def select_probes(r,u,y,library,pool,count):
    # Candidates trained on the initial six pilots only.
    candidates=models(r,u,y,{**family(r,u,y),**{'reuse'+str(i):q for i,q in library}})
    candidates['plain']=fit(r,u,y,[],'wide')
    preds={name:m.rollout(pool) for name,m in candidates.items()}
    scores={name:risk(m.rollout(u),y) for name,m in candidates.items()}
    reps={}
    for name in sorted(scores,key=scores.get):reps.setdefault(name.split('/')[0],name)
    order=list(reps.values())
    v=np.stack([preds[k] for k in order])
    doubt=np.sqrt(np.var(v,axis=0).mean((1,2)))
    # Directly ask where clearing the hypothesized states changes predictions.
    best=candidates[order[0]]
    contrast=abs(best.rollout(pool,True)-v[0]).mean((1,2))
    def norm(a):return a/(a.mean()+1e-8)
    utility=norm(doubt)+.27*norm(contrast)
    def pick(strategy):
        chosen=[]
        prior=u.copy()
        for _ in range(count):
            dist=np.sqrt(((pool[:,None]-prior[None])**2).mean((2,3))).min(1)
            value=norm(dist) if strategy=='coverage' else norm(dist)+.72*utility
            value[chosen]=-np.inf
            i=int(np.argmax(value));chosen.append(i)
            prior=np.concatenate([prior,pool[i:i+1]])
        return chosen
    return dict(active=pick('active'),coverage=pick('coverage'),random=list(range(count)),
                fit=order[0],utility=utility.tolist())

class Agent:
    def __init__(self):
        self.controller=old.Agent();self.library=[];self.history=set();self.clock=0
    def update(self,r,u,y):
        options,legacy,graphs=learn(r,u,y,self.controller,self.library)
        chosen=lookup(options)
        new_graphs=[z for k,z in graphs.items() if not k.startswith('reuse')]
        known={key(topology(z)) for z in new_graphs}
        fresh=chosen.action=='create' and key(topology(chosen.m.nodes)) not in self.history
        self.history.update(known)
        if chosen.action=='create':
            self.library=(self.library+[(self.clock,json.loads(dump(chosen.m.nodes)))])[-4:]
        if chosen.action=='reuse':
            assert any(i==chosen.src and key(z)==key(chosen.m.nodes) for i,z in self.library)
        self.clock+=1
        self.controller=old.Agent.restore(old.encode(self.controller.record()))
        return chosen,options,legacy,dict(fresh=fresh,topologies=sorted(known),candidates=graphs,
            library=[(i,key(z)) for i,z in self.library],selected=chosen.data(),
            scores=[q.data() for q in options])
