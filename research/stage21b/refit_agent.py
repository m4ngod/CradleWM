"""Second study, full-data induction. No simulator access."""
from agentb import *
import coupled

def transform(op,u,erase=False):
    tag,nodes=op
    return (coupled if tag=='pair' else bank).features(nodes,u,clear=erase)
def shape(op):
    tag,nodes=op
    return key([tag,(coupled if tag=='pair' else bank).topology(nodes)])
def design(op,x,erase=False):
    f=transform(op,x,erase)
    return np.concatenate([np.ones_like(x[...,:1]),x,f],-1)
class Model:
    def __init__(self,op,r,u,y,erase=False):
        self.op=op;self.erase=erase
        self.offset=r.mean(0)
        z=y-self.offset
        self.clip=np.maximum(.8,2.2*abs(z).max((0,1)))
        x=np.concatenate([last(z),design(op,u,erase)],-1).reshape(len(u)*8,-1)
        penalty=np.full(x.shape[1],.04 if len(u)>=8 else .08)
        penalty[:5]*=3.5
        self.w=reg(x,z.reshape(-1,5),penalty)
    def rollout(self,u):
        z=design(self.op,u,self.erase)@self.w[5:]
        h=np.zeros((len(u),5))
        for i in range(u.shape[1]):
            h=np.clip(z[:,i]+h@self.w[:5],-self.clip,self.clip)
            z[:,i]=h
        return z+self.offset

def programs(r,x,y):
    v={'sparse_'+k:['sparse',q] for k,q in bank.propose(r,x,y).items()}
    v['pair']=['pair',coupled.propose(r,x,y)]
    return v
def extra(r,x,y,library):
    d=programs(r,x,y)
    d.update({'use'+str(i):op for i,op in library})
    m={k:Model(op,r,x,y) for k,op in d.items()}
    m.update(fixed_set(r,x,y))
    return m
def scores(r,u,y,library):
    losses={}
    for i in range(3):
        v=np.arange(len(u))%3==i
        for name,m in extra(r,u[~v],y[~v],library).items():
            losses[name]=losses.get(name,0.)+risk(m.rollout(u[v]),y[v])/3
    for k in losses:
        losses[k]+=.004 if k in FIX or k.startswith('use') else .014
    return losses
def sample(r,u,y,library,pool):
    # D-optimal features for probe design plus cross-model prediction gaps.
    m=extra(r,u,y,library)
    preds=np.stack([t.rollout(pool) for t in m.values()])
    err=np.array([risk(t.rollout(u),y) for t in m.values()])
    mass=np.exp(-(err-err.min())/max(.05,np.median(err)))
    mass/=mass.sum()
    diff=preds-np.average(preds,axis=0,weights=mass)
    dis=np.sqrt(np.average((diff**2).mean((2,3)),axis=0,weights=mass))
    dis=np.clip(dis/(dis.mean()+1.e-8),0,2)
    # Prioritize histories covering independent modes, including the saved operators.
    inputs=np.concatenate([u,pool])
    features=[design(t.op,inputs) for t in m.values() if isinstance(t,Model)]
    features.append(expand(basis(u,'fixed'),inputs,'poly'))
    utilities=[]
    for X in features:
        s=np.sqrt((X*X).mean((0,1))+.05)
        z=X/s
        z0=z[:len(u)].reshape(-1,len(s))
        matrix=z0.T@z0+.7*np.eye(len(s))
        a=z[len(u):]
        utilities.append([matrix,a.transpose(0,2,1)@a])
    chosen=[]
    for _ in range(3):
        gains=np.mean([np.linalg.slogdet(a+b)[1]-np.linalg.slogdet(a)[1] for a,b in utilities],0)
        value=gains/(gains.mean()+1.e-8)+.28*dis
        value[chosen]=-np.inf
        j=int(np.argmax(value));chosen.append(j)
        for a,b in utilities:a+=b[j]
    return chosen

class Refit:
    def __init__(self):
        self.baseline=prev.Agent()
        self.library=[];self.known=set();self.index=0
    def train(self,r,u,y):
        w,opts,menu,_=self.baseline.update(r,u,y)
        values=scores(r,u,y,self.library)
        fits=extra(r,u,y,self.library)
        values['previous']=float(w.value);fits['previous']=w.m
        def choose(allow):return min((k for k in values if allow(k)),key=values.get)
        winner=choose(lambda k:True)
        cold=old.select([q for q in menu if q.action in old.LOCAL])
        bestlocal=min([q for q in opts if q.action=='create'],key=lambda q:q.value)
        cold0,loss=(cold.m,cold.score) if cold.score<=bestlocal.value else (bestlocal.m,bestlocal.value)
        loc=choose(lambda k:k!='previous' and not k.startswith('use'))
        ctrls=dict(stage21=w.m,noreuse=fits[choose(lambda k:not k.startswith('use'))],
                nopair=fits[choose(lambda k:k!='pair')],cold=cold0 if loss<=values[loc] else fits[loc],
                fixed=fits['fixed'],main=fits[winner])
        created=winner.startswith('sparse_') or winner=='pair'
        reuse=winner.startswith('use')
        op=fits[winner].op if created or reuse else None
        source=int(winner[3:]) if reuse else -1
        if reuse:assert any(i==source and key(q)==key(op) for i,q in self.library)
        shapes={k:shape(t.op) for k,t in fits.items() if k=='pair' or k.startswith('sparse_')}
        fresh=created and shape(op) not in self.known
        self.known.update(shapes.values())
        if created:self.library=(self.library+[(self.index,json.loads(dump(op)))])[-4:]
        if op:
            erased=deepcopy(fits[winner]);erased.erase=True
            ctrls.update(clear=erased,instant=Model(op,r,u,y,True))
            np.testing.assert_allclose(transform(op,u,True),transform(op,u.reshape(-1,1,2)).reshape(len(u),8,-1),atol=1.e-10)
        else:ctrls.update(clear=fits[winner],instant=fits[winner])
        log=dict(k=self.index,winner=winner,created=created,src=source,op=op,novel=fresh,shapes=shapes,
               scores=values,order=list(values),stage21=w.data(),memory=[(i,key(q)) for i,q in self.library],
               proposed={k:t.op for k,t in fits.items() if k in shapes})
        self.index+=1
        prior=[q.m for q in menu]+[q.m for q in opts]+[fits[k] for k in fits if k.startswith('use') or k in FIX]
        return ctrls,log,prior,[fits[k] for k in shapes],[fits[k] for k in FIX]
