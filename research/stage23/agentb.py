"""Observation-only construction, compatibility testing and selection."""
from base21 import *
sys.path.insert(0,str(P/'code'))
import statebank as bank
import learner21 as prev
from learner21 import old
from independent import fit as identify
from copy import deepcopy

def basis(x,style):
    if style=='static':p=[0.,0.,0.]
    elif style=='fixed':p=[.72]*3
    elif style=='multi':p=[.35,.72,.92]
    else:
        assert style=='wide'
        p=[.35,.72,.92]*3
    a=np.pi*np.array([0,.5,.25])
    if style=='wide':a=a.repeat(3)
    return [unpack(np.array([b,v,0,1.,0.,-1,0.,0.])) for b,v in zip(a,p)]
FIX=('static','fixed','multi','wide')

def signal(nodes,x,style,erase=False):
    if style=='bank':
        return bank.features(nodes,x,clear=erase)
    levels=execute(nodes,x,erase)[1]
    return np.stack([f*.6 for z in levels for f in [z,abs(z),z*z,z*abs(z)]],-1)
def expand(nodes,x,style,erase=False):
    z=signal(nodes,x,style,erase)
    return np.concatenate([np.ones_like(x[:,:,:1]),x,z],-1)
class Linear:
    def __init__(self,nodes,style,r,u,y,erase=False):
        self.nodes=nodes;self.style=style;self.erase=erase
        self.offset=r.mean(0);v=y-self.offset
        self.clip=np.maximum(.8,2.2*abs(v).max((0,1)))
        A=np.concatenate([last(v),expand(nodes,u,style,erase)],-1).reshape(len(u)*8,-1)
        penalty=np.full(A.shape[1],.068 if len(u)>=6 else .26)
        penalty[:5]*=1.6
        self.w=reg(A,v.reshape(-1,5),penalty)
    def rollout(self,x):
        v=expand(self.nodes,x,self.style,self.erase)@self.w[5:]
        last0=np.zeros((len(x),5))
        for j in range(x.shape[1]):
            last0=np.clip(v[:,j]+last0@self.w[:5],-self.clip,self.clip)
            v[:,j]=last0
        return v+self.offset
def fixed_set(r,u,y):
    return {name:Linear(basis(u,name),'poly',r,u,y) for name in FIX}

def reset_nodes(nodes):
    if nodes[0]['op']!='split':return nodes
    ans=deepcopy(nodes)
    w=np.array(ans[0]['coef'])
    for i in (9,15,21):w[3:5]+=.43*w[i:i+2]
    ans[0]['coef']=w.tolist()
    return ans

def without_state(m,r,u,y):
    if isinstance(m,Linear):
        cleared=deepcopy(m);cleared.erase=True
        refit=Linear(m.nodes,m.style,r,u,y,True)
    else:
        clean=reset_nodes(m.nodes)
        cleared=deepcopy(m);cleared.nodes=clean;cleared.instant=True
        refit=fit(r,u,y,clean,m.style,True)
    return cleared,refit

def signature(op):
    tag,nodes=op
    return key([tag,bank.topology(nodes) if tag=='b' else topology(nodes)])
def temporal(op):
    tag,nodes=op
    if tag=='b':return bool(bank.stateful(nodes))
    if nodes[0]['op']=='split':return any(i>=7 for i in topology(nodes)[0]['terms'])
    return any(t['integrate'] or t['hold'] or t['tail'] or t['link']>=0 for t in topology(nodes))

@dataclass
class Item:
    name:str
    m:object
    kind:str
    op:object=None
    src:int=-1
    @property
    def fresh(self):return self.kind in ('create','bank')
    @property
    def saved(self):return self.kind=='use'
    def desc(self):return dict(name=self.name,kind=self.kind,src=self.src,op=self.op,
            digest=key(self.op) if self.op else '',shape=signature(self.op) if self.op else '',
            stateful=temporal(self.op) if self.op else False)
def instantiate(name,op,idx,r,u,y):
    tag,nodes=op
    kind='use' if idx>=0 else ('bank' if tag=='b' else 'create')
    if tag=='b':return [Item(name+'/bank',Linear(nodes,'bank',r,u,y),kind,op,idx)]
    styles=('mode','base') if nodes[0]['op']=='split' else prev.STYLES
    return [Item(name+'/'+style,fit(r,u,y,nodes,style),kind,op,idx) for style in styles]

class Memory:
    def __init__(self):
        self.old=old.Agent()
        self.known=set();self.library=[];self.t=0
    def offer(self,r,u,y):
        w,m,_=self.old.update(old.Case(r,u,y))
        self.old=old.Agent.restore(old.encode(self.old.record()))
        cold=old.select([a for a in m if a.action in old.LOCAL])
        choices=[Item('older',w.m,'legacy'),Item('local',cold.m,'local'),
            Item('sysid',identify(u,y,r),'local')]
        choices.extend(Item(a,b,'fixed') for a,b in fixed_set(r,u,y).items())
        for name,nodes in prev.family(r,u,y).items():
            choices.extend(instantiate(name,['a',nodes],-1,r,u,y))
        for name,nodes in bank.propose(r,u,y).items():
            choices.extend(instantiate('b_'+name,['b',nodes],-1,r,u,y))
        for idx,op in self.library:
            choices.extend(instantiate('reuse'+str(idx),op,idx,r,u,y))
        assert len(set(z.name for z in choices))==len(choices)
        return choices,m
    def update(self,items,w):
        d=w.desc()
        new=w.fresh and d['shape'] not in self.known
        self.known.update(signature(z.op) for z in items if z.fresh)
        if w.fresh:
            self.library=(self.library+[(self.t,json.loads(dump(w.op)))])[-4:]
        if w.saved:assert any(i==w.src and key(op)==d['digest'] for i,op in self.library)
        self.t+=1
        return new

def choose_paths(items,r,u,y,pool):
    # Treat each candidate as a possible outcome. A query is represented by the
    # matrix of pairwise losses. Approximate the pool's decision problem using
    # three representative queries. Emphasize comparisons across reuse origins.
    forecasts=np.stack([q.m.rollout(pool) for q in items])
    quality=np.array([risk(q.m.rollout(u),y) for q in items])
    # Avoid assigning all the prior mass to a generator with many readouts.
    group=np.array([('saved'+str(q.src) if q.saved else q.name.split('/')[0]) for q in items])
    size=(group[:,None]==group[None,:]).sum(0)
    mass=np.exp(-np.minimum(7,(quality-quality.min())/max(.08,np.median(quality))))/np.sqrt(size)
    mass/=mass.sum()
    i,j=np.triu_indices(len(items),1)
    pair=mass[i]*mass[j]
    pair*=1+np.array([int((items[a].saved or items[b].saved) and items[a].src!=items[b].src)
                       for a,b in zip(i,j)])
    loss=abs(forecasts[i]-forecasts[j])
    loss=.58*loss.mean((2,3))+.42*loss[:,:,-1].mean(-1)
    # Relative pairwise losses identify which hypotheses are separated by a path.
    Z=(loss/(.08+loss.mean(1,keepdims=True))*np.sqrt(pair[:,None])).T
    center=Z.mean(0)
    gram=Z@Z.T
    dist=np.maximum(np.diag(gram)[:,None]+np.diag(gram)[None,:]-2*gram,0)
    raw=((pool[:,None]-pool[None,:])**2).mean((2,3))
    dd=dist/max(1.e-10,dist.mean())+.18*raw/max(1.e-10,raw.mean())
    chosen=[];total=np.zeros_like(center)
    running=np.full(len(pool),np.inf)
    for k in range(3):
        score=((Z+total-(k+1)*center)**2).sum(1)/max(1.e-10,dist.mean())+.85*np.minimum(running[:,None],dd).mean(0)
        score[chosen]=np.inf
        idx=int(np.argmin(score));chosen.append(idx);total+=Z[idx]
        running=np.minimum(running,dd[:,idx])
    return chosen
def coverage(u,pool):
    ids=[]
    for _ in range(3):
        score=((pool[:,None]-u[None,:])**2).mean((2,3)).min(1)
        score[ids]=-np.inf
        idx=int(np.argmax(score));ids.append(idx);u=np.concatenate([u,pool[idx:idx+1]],0)
    return ids
def rank(items,x,y):
    return {q.name:risk(q.m.rollout(x),y) for q in items}
def select(items,scores):
    return min(items,key=lambda q:scores[q.name])
