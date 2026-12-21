"""Budgeted continual learning with counterfactual validation credit."""
from engine17 import *
from dataclasses import dataclass
from itertools import combinations

K=5
ANCHOR=np.random.default_rng(170701).uniform(-1,1,(3,8,2))
SPECS=[(1,.09,2),(1,.16,5),(1,.055,9),(2,.055,2),(2,.055,9),
       (2,.46,9),(3,.21,9),(4,.1,9),(1,.55,9)]
COST={'fresh':.009,'program':.014,'keep':0.,'sensor':.002,'state':.003,'law':.007,
      'cross':.007,'join':.002,'patch':.006,'graft':.008}
def loss(yhat,y):
    z=np.abs(yhat-y)
    return float(.58*z.mean()+.42*z[:,-1].mean())

@dataclass
class Cand:
    m:Unit
    how:str
    par:tuple
    arg:int
    risk:float
    evidence:float=0.
    def total(self):
        return self.risk+COST[self.how]-self.evidence
    def meta(self):
        return dict(action=self.how,parents=list(self.par),arg=self.arg,risk=self.risk,bonus=self.evidence,keys=self.m.keys())

class Problem:
    """Fit on whole trajectories. A cache only deduplicates identical function calls across arms."""
    def __init__(self,reset,u,y):
        self.r,self.u,self.y=reset,u,y
        self.sensor=np.stack([reset.mean(0),np.ones(5)])
        masks=[np.arange(12)%3==i for i in range(3)]+[np.zeros(12,bool)]
        self.folds=[(u[~h],y[~h],u[h],y[h]) for h in masks]
        self.memo={}
        self.fresh=self.build()
    def item(self,models,how,par=(),arg=-1):
        risk=np.mean([loss(m.rollout(u),y) for m,(_,_,u,y) in zip(models,self.folds[:3])])
        return Cand(models[-1],how,par,arg,float(risk))
    def build(self):
        bins={}
        for u,y,_,_ in self.folds:
            data={p:batch(u,y,self.sensor,p) for p in (1,2,3,4)}
            for j,(p,r,d) in enumerate(SPECS):
                m=train(data[p],p,r,d,self.sensor)
                bins.setdefault(('fresh',j),[]).append(m)
                if j in (2,4):
                    x,a,t,z=data[p]
                    errs=residual(m,data[p])
                    trees=generate(x[:,:5],t,errs)
                    for k in (1,4):
                        new=train(data[p],p,r,d,self.sensor,trees[:k])
                        bins.setdefault(('program',10*j+k),[]).append(new)
        return [self.item(v,a,(),b) for (a,b),v in bins.items()]
    def local(self,i,m,edit,signature):
        which=(i,digest(m.export()),edit,digest(signature))
        if which in self.memo:return self.memo[which]
        p=len(m.w)//5
        proposals={}
        full=m.rollout(self.u)
        cand=[Cand(m,'keep',(i,),-1,loss(full,self.y))]
        old=np.asarray(signature)
        change=self.y[:3]-old
        delta=np.abs(change).mean()
        if delta<.105:cand[0].evidence=.17
        if edit:
            for fold,(u,y,_,_) in enumerate(self.folds):
                data=batch(u,y,m.sensor,p)
                def put(h,a,z):proposals.setdefault((h,a),[]).append(z)
                put('state',-1,start(m,data))
                prediction=m.rollout(u)
                put('state',0,correct_start(m,y,prediction))
                for j,z in enumerate(calibrate(m,u,y,prediction)):put('sensor',j,z)
                take=np.arange(3)!=fold
                a=old[take]-m.sensor[0]
                b=self.y[:3][take]-m.sensor[0]
                gain=np.clip(((a*b).sum((0,1))+.02)/((a*a).sum((0,1))+.02),-4,4)
                for j in range(5):
                    s=m.sensor.copy()
                    s[1,j]*=gain[j] if abs(gain[j])>.12 else .12
                    put('sensor',5+j,replace(m,sensor=s))
                # Reestimate dynamics with the historical input transform and untouched registers.
                for order in (1,2):
                    d=data if order==p else batch(u,y,m.sensor,order)
                    put('law',order,train(d,order,.09,9,m.sensor,m.ex,m.drive,m.state))
                    if m.ex:
                        put('law',order+2,train(d,order,.09,9,m.sensor,[],m.drive,m.state))
                if m.ex:
                    new,j=edit_node(m,data)
                    put('patch',-1,new)
            for (a,b),v in proposals.items():
                obj=self.item(v,a,(i,),b)
                # A causal signature can favor retaining a calibrated explanation.
                if a=='sensor' and b>=5:
                    j=b-5
                    left=change.copy()
                    left[:,:,j]-=(old[:,:,j]-m.sensor[0,j])*(v[-1].sensor[1,j]/m.sensor[1,j]-1)
                    if delta>.115 and abs(left).mean()<.095:obj.evidence=.12
                if a=='state' and delta>.135 and abs(change-change.mean(0)).mean()<.125:
                    obj.evidence=.039
                cand.append(obj)
        self.memo[which]=cand
        return cand
    def pair(self,i,m,j,d):
        key=('cross',i,digest(m.export()),j,digest(d.export()))
        if key not in self.memo:
            cross=[];grafts=[]
            for u,y,_,_ in self.folds:
                data=batch(u,y,m.sensor,len(m.w)//5)
                cross.append(wire(m,d,data))
                if d.ex and not m.ex:
                    X,A,U,Y=data
                    w=ridge(evaluate(d.ex,X[:,:5],U),residual(m,data),.3)
                    grafts.append(replace(m,ex=d.ex,E=w))
            z=[self.item(cross,'cross',(i,j))]
            if grafts:z.append(self.item(grafts,'graft',(i,j)))
            self.memo[key]=z
        return self.memo[key]
    def menu(self,bank,mode):
        fresh=[q for q in self.fresh if mode!='plain' or q.how=='fresh']
        opts=list(fresh)
        edit=mode!='off'
        ms={b['i']:Unit.restore(b['m']) for b in bank}
        for b in bank:
            i=b['i']
            opts+=self.local(i,ms[i],edit,b['pilot'])
        if edit:
            for i,m in ms.items():
                for j,d in ms.items():
                    if i!=j and digest(m.drive)!=digest(d.drive):
                        opts+=self.pair(i,m,j,d)
            for i,m in ms.items():
                parts=[b for b in bank if b['par']==[i] and b['how'] in ['state','sensor','law']]
                for n in (2,3):
                    for sub in combinations(parts,n):
                        q={b['how']:ms[b['i']] for b in sub}
                        if len(q)!=n:continue
                        base=q.get('law',m)
                        w=replace(base,state=q.get('state',m).state,sensor=q.get('sensor',m).sensor)
                        src=(i,)+tuple(b['i'] for b in sub)
                        opts.append(Cand(w,'join',src,-1,loss(w.rollout(self.u),self.y),.014))
        return opts

def choose(items):return min(items,key=lambda q:q.total())

class Bank:
    def __init__(self,mode='value'):
        self.mode=mode
        self.rows=[]
        self.clock=0
    def step(self,case):
        opts=case.menu(self.rows,self.mode)
        pick=choose(opts)
        # Score an entry by validation loss avoided when every direct use of it is removed.
        # Each retained complete model pays one slot. A copied expression is part of the model.
        for b in self.rows:
            i=b['i']
            alt=choose([q for q in opts if i not in q.par])
            best=min(q.risk for q in opts if i in q.par)
            credit=max(0.,alt.risk-best)
            opportunity=max(0.,choose(case.fresh if self.mode!='plain' else [q for q in case.fresh if q.how=='fresh']).risk-best)
            b['credit']=.89*b['credit']+.6*credit+.4*opportunity
            if i in pick.par:b['last']=self.clock
        removed=-1
        if pick.how!='keep':
            if len(self.rows)==K:
                def priority(b):
                    if self.mode=='fifo':return b['i']
                    if self.mode=='lru':return b['last']
                    redundancy=min(np.mean(np.abs(np.array(b['pilot'])-d['pilot']))
                                   for d in self.rows if d!=b)
                    if self.mode=='diverse':return (redundancy,b['last'])
                    return (b['credit']+.08*min(1.7,redundancy),b['last'])
                victim=min(self.rows,key=priority)
                removed=victim['i']
                self.rows.remove(victim)
            self.rows.append(dict(i=self.clock,m=pick.m.export(),par=list(pick.par),how=pick.how,pilot=case.y[:3],
                         arg=pick.arg,last=self.clock,credit=0.))
        self.clock+=1
        # Round-trip through JSON on every visit.
        copied=encode(self.rows)
        self.rows=json.loads(copied)
        assert len(self.rows)<=K and all(digest(Unit.restore(b['m']).export())==digest(b['m']) for b in self.rows)
        return pick,opts,removed

def plans(rows,reset,u,y,pool):
    sensor=np.stack((reset.mean(0),np.ones(5)))
    forecasts=[train(batch(u,y,sensor,p),p,.15,9,sensor).rollout(pool) for p in (1,2)]
    models=[Unit.restore(b['m']) for b in rows]
    rank=sorted(models,key=lambda m:loss(m.rollout(u),y))
    forecasts.extend(m.rollout(pool) for m in rank[:2])
    score=np.std(forecasts,axis=0).mean((1,2))
    return np.argsort(-score,kind='stable')[:3].tolist()

