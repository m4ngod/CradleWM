"""Continuous inference on paid prefixes. This module has no environment metadata."""
from engine17 import (Unit,train,batch,residual,correct_start,history,lift,pulse,
                      raw,digest,encode,ridge,generate,wire)
from agent17 import loss
import graph19 as G
from dataclasses import dataclass,replace
from language18 import induce,step,shape,design
import numpy as np
import json

def stateful(op):
    if 'nodes' in op:return any(z['parent']>=0 or z['a'] for z in op['nodes'])
    return any(node[1][-1]!=0 for node in op["code"])

@dataclass
class Box:
    base:Unit
    op:object=None
    coeff:object=None
    def record(self):
        return dict(base=self.base.export(),op=self.op,coeff=self.coeff)
    @classmethod
    def load(cls,d):
        return cls(Unit.restore(d['base']),d['op'],None if d['coeff'] is None else np.array(d['coeff']))
    def key(self):return digest(self.record())
    def parts(self):
        d=self.base.keys()
        d['op']=digest(self.op)
        d['coeff']=digest(self.coeff)
        return d
    def rollout(self,u,forget=False,cut=False):
        if self.op is None:return self.base.rollout(u)
        m=self.base
        n,t,_=u.shape
        p=len(m.w)//5
        drive=history(lift(u)@m.drive,p).reshape(n,t,-1)@m.link
        force=drive+(pulse(t)@m.state+m.b)
        x=np.zeros((n,p*5));out=np.empty((n,t,5));z=np.zeros(n)
        circuit='nodes' in self.op
        if circuit:force=force+G.execute(self.op,u,forget,cut)@self.coeff
        for i in range(t):
            pred=raw(x,m.w,force[:,i],m.ex,m.E,u[:,i])
            if not circuit:
                z=step(self.op,x[:,:5],u[:,i],np.zeros(n) if forget else z)
                pred+=z[:,None]*self.coeff
            out[:,i]=np.clip(pred,-16.,16.)
            if p>1:x[:,5:]=x[:,:-5].copy()
            x[:,:5]=out[:,i]
        return out*m.sensor[1]+m.sensor[0]

@dataclass
class Proposal:
    m:Box
    action:str
    src:tuple
    cost:float
    score:float
    def value(self):return self.score+self.cost
    def info(self):
        return dict(key=self.m.key(),action=self.action,src=self.src,risk=self.score,cost=self.cost,
                    parts=self.m.parts(),op=self.m.op)
def best(items):return min(items,key=Proposal.value)

def operator_fit(m,d,op):
    if op is None:return Box(m)
    X,A,U,Y=d
    z=design([op],X[:,:5].reshape(-1,8,5),U.reshape(-1,8,2)).reshape(-1,1)
    weight=ridge(z,residual(m,d),.18)[0]
    return Box(m,op,weight)

def joint(m,d,op):
    """Bind an induced instruction and reestimate the surrounding recurrence."""
    if op is None:return Box(m)
    X,A,U,Y=d
    z=design([op],X[:,:5].reshape(-1,8,5),U.reshape(-1,8,2)).reshape(-1,1)
    a=(A@m.drive).reshape(len(Y),-1)
    f=np.column_stack([X,a,np.ones(len(X)),np.tile(pulse(8),(len(X)//8,1)),z])
    v=ridge(f,Y,np.r_[np.repeat(.2,X.shape[1]),np.repeat(.12,a.shape[1]),1.2,.22,.32,1.5,.055])
    h=X.shape[1]
    return Box(replace(m,w=v[:h],link=v[h:-5],b=v[-5],state=v[-4:-1]),op,v[-1])

def deviation(y,z):return float(np.mean(abs(y-z)))

def scale_probe(base,old,new):
    # Offset stays unchanged. Search one sensor channel of the old readout.
    a=old-base.sensor[0];b=new-base.sensor[0]
    gain=np.clip(((a*b).sum((0,1))+.03)/((a*a).sum((0,1))+.03),-4,4)
    save=(abs(a-b)-abs(a*gain-b)).mean((0,1))
    j=int(save.argmax())
    sensor=base.sensor.copy()
    sensor[1,j]*=gain[j] if abs(gain[j])>.12 else .12
    return replace(base,sensor=sensor),float(deviation(a,b)-save[j]/a.shape[-1]),j

def newfit(u,y,sensor,lang):
    # Each fold grows programs from its fitting trajectories only.
    n=len(u)
    specs=[(1,.32,2),(1,.18,5),(1,.12,9),(2,.24,9),(2,.065,9),(3,.22,9)]
    if n<=3:specs=[(1,.25,2),(1,1.1,2),(1,.36,5),(2,.85,2),(2,.48,5),(2,.42,9)]
    out=[]
    for p,r,d in specs:
        data=batch(u,y,sensor,p)
        out.append(Box(train(data,p,r,d,sensor)))
    if n>=2 and lang:
        for idx in (2,4):
            p,r,d=specs[idx]
            data=batch(u,y,sensor,p)
            X,A,U,Y=data
            ex=generate(X[:,:5],U,residual(out[idx].base,data))
            for count in (1,4):
                out.append(Box(train(data,p,r,d,sensor,ex[:count])))
    return out

class Case:
    def __init__(self,r,u,y,lang=True):
        self.lang=lang
        self.r,self.u,self.y=r,u,y
        self.n=n=len(u)
        self.sensor=np.stack([r.mean(0),np.ones(5)])
        self.folds=[]
        if n>1:
            for i in range(min(3,n)):
                mask=np.arange(n)%min(3,n)==i
                self.folds.append((~mask,mask))
        self.folds.append((np.ones(n,bool),np.zeros(n,bool)))
        self.cache={}
        self.new=[];self.novel=[];self.attempt=[]
        self._prepare()
    def cv(self,models,action,src,cost):
        if self.n==1:
            risk=loss(models[-1].rollout(self.u)[:,5:],self.y[:,5:])
        else:
            risk=sum(v.sum()*loss(m.rollout(self.u[v]),self.y[v]) for m,(_,v)
                     in zip(models[:-1],self.folds[:-1]))/self.n
        return Proposal(models[-1],action,src,cost,float(risk))
    def _prepare(self):
        n=self.n
        self.groups=[newfit(self.u[a],self.y[a],self.sensor,self.lang) for a,_ in self.folds]
        for j,models in enumerate(zip(*self.groups)):
            if n==1 and j!=1:continue
            self.new.append(self.cv(models,'tree' if j>=6 else 'fresh',(),.012+(.003 if j>=6 else 0)))
        self.carrier=Box(train(batch(self.u,self.y,self.sensor,2),2,.18,9,self.sensor))
        if self.lang and n>=6:
            bank=[]
            tables=[]
            for (take,_),group in zip(self.folds,self.groups):
                u=self.u[take];y=self.y[take]
                op=G.grow(u,(y-self.sensor[0]))
                tables.append([Box(*G.bind(group[0].base,u,y,G.surface(u,y,axes),True))
                               for axes in ([0],[1],[0,1])])
                results=[]
                if op:
                    for depth,feedback in [(1,True),(3,True),(5,True),(5,False)]:
                        fragment={'nodes':op['nodes'][:depth]}
                        results.append(Box(*G.bind(group[0].base,u,y,fragment,feedback)))
                bank.append(results)
            for models in zip(*bank):
                self.novel.append(self.cv(models,'graph',(),.016))
            for models in zip(*tables):
                self.novel.append(self.cv(models,'table',(),.016))
        self.grow=self.lang and n>=6 and min(q.score for q in self.new)>.095
        if self.grow:
            for idx in (2,4,0):
                bins=[[] for _ in range(3)]
                for (take,_),group in zip(self.folds,self.groups):
                    m=group[idx].base
                    data=batch(self.u[take],self.y[take],self.sensor,len(m.w)//5)
                    errors=residual(m,data).reshape(-1,8,5)
                    if idx==0:
                        # Another proxy is the part of the response unexplained by
                        # instantaneous actuation, before autoregression absorbs memory.
                        Y=data[3];T=np.column_stack((np.ones(len(Y)),data[2]))
                        errors=(Y-T@ridge(T,Y,.2)).reshape(-1,8,5)
                    ops=induce(data[0][:,:5].reshape(-1,8,5),self.u[take],errors)
                    for j in range(3):
                        bind=joint if idx!=4 else operator_fit
                        bins[j].append(bind(m,data,ops[j] if len(ops)>j else None))
                for models in bins:
                    if all(m.op is not None for m in models):
                        self.novel.append(self.cv(models,'invent',(),.017))
    def single(self,b):
        m=Box.load(b['model']);base=m.base;i=b['id']
        cache=('one',i,m.key(),digest(b['y']))
        if cache in self.cache:return self.cache[cache]
        same=(len(b['y'])>=min(3,self.n) and np.array_equal(self.u[:min(3,self.n)],np.array(b['u'])[:min(3,self.n)]))
        past=np.asarray(b['y'])
        common=min(self.n,len(past),3)
        now=self.y[:common];prev=past[:common]
        dist=deviation(now,prev)
        keep=Proposal(m,'keep',(i,),-.28 if same and dist<.11 else .0,loss(m.rollout(self.u),self.y))
        out=[keep]
        if self.n>1:
            scales=[];starts=[];laws=[]
            for take,_ in self.folds:
                v,u=self.y[take],self.u[take]
                forecast=m.rollout(u)
                ta=take[:common]
                if same and ta.any():
                    a,b0=prev[ta],now[ta]
                else:a,b0=forecast,v
                scales.append(replace(m,base=scale_probe(base,a,b0)[0]))
                starts.append(replace(m,base=correct_start(base,b0,a)))
                target=v
                if m.op and 'nodes' in m.op:
                    target=v-(G.execute(m.op,u)@m.coeff)*base.sensor[1]
                data=batch(u,target,base.sensor,len(base.w)//5)
                other=train(data,len(base.w)//5,.1 if len(u)>=6 else .39,9,base.sensor,
                            base.ex,base.drive,base.state)
                laws.append(replace(m,base=other))
            single=scale_probe(base,prev,now)[1]
            effect=same and single<.098 and dist>.113
            consistent=same and dist>.14 and deviation(now-prev,(now-prev).mean(0))<.135
            out+=[self.cv(scales,'sensor',(i,),-.22 if effect else .007),
                  self.cv(starts,'state',(i,),-.083 if consistent else .009),
                  self.cv(laws,'law',(i,),.013)]
        self.cache[cache]=out
        return out
    def reuse(self,entry):
        op=entry['op'];i=entry['id']
        cache=('reuse',digest(op),i)
        if cache in self.cache:return self.cache[cache]
        result=[]
        if 'nodes' in op:
            if self.n>=3:
                for fb in [True,False]:
                    models=[Box(*G.bind(group[0].base,self.u[take],self.y[take],op,fb))
                            for (take,_),group in zip(self.folds,self.groups)]
                    result.append(self.cv(models,'reuse',(i,),.01))
        elif self.n>1:
            for index in (0,2,4):
                models=[]
                for (take,_),group in zip(self.folds,self.groups):
                    m=group[index].base
                    d=batch(self.u[take],self.y[take],self.sensor,len(m.w)//5)
                    models.append((joint if index!=4 else operator_fit)(m,d,op))
                result.append(self.cv(models,'reuse',(i,),.011))
        self.cache[cache]=result
        return result
    def swap(self,b,d):
        a=Box.load(b['carrier']).base
        x=Box.load(d['carrier']).base
        src=(b['id'],d['id'])
        key=('swap',src,digest(a.export()),digest(x.export()))
        if key in self.cache:return self.cache[key]
        # No target refit. A's entire temporal part and B's complete action filter.
        m=Box(replace(a,drive=x.drive,link=x.link))
        z=Proposal(m,'swap',src,.003,loss(m.rollout(self.u),self.y))
        self.cache[key]=z
        return z
    def menu(self,rows,lex,expand):
        opts=list(self.new)
        if expand:opts.extend(self.novel)
        for item in lex:
            opts.extend(self.reuse(item))
        for b in rows:
            opts.extend(self.single(b))
            for d in rows:
                if d['id']!=b['id']:opts.append(self.swap(b,d))
            # Assemble verified historical changes on the same actual parent.
            edits={c['act']:c for c in rows if c['src']==[b['id']] and c['act'] in ('state','sensor','law')}
            if len(edits)==3:
                s,g,h=[edits[k] for k in ('state','sensor','law')]
                m=Box.load(h['model'])
                mix=replace(m,base=replace(m.base,state=Box.load(s['model']).base.state,
                           sensor=Box.load(g['model']).base.sensor))
                opts.append(Proposal(mix,'join',(b['id'],s['id'],g['id'],h['id']),.003,
                                     loss(mix.rollout(self.u),self.y)))
        return opts

