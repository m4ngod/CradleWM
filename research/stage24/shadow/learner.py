"""Observation-only learning. No role or family metadata is used."""
from refit_agent import *
import programs23 as novel
class Cascade:
    def __init__(self,op,r,u,y,erase=False):
        self.op=op;self.erase=erase
        self.offset=r.mean(0);z=y-self.offset
        self.clip=np.maximum(.8,2.2*abs(z).max((0,1)))
        x=np.concatenate([last(z),self.features(u)],-1).reshape(len(u)*8,-1)
        penalty=np.full(x.shape[1],.04 if len(u)>=8 else .08)
        penalty[:5]*=3.5
        self.w=reg(x,z.reshape(-1,5),penalty)
    def features(self,u):
        f=novel.features(self.op[1],u,self.erase)
        return np.concatenate([np.ones_like(u[...,:1]),u,f],-1)
    def rollout(self,u):
        z=self.features(u)@self.w[5:]
        h=np.zeros((len(u),5))
        for i in range(u.shape[1]):
            h=np.clip(z[:,i]+h@self.w[:5],-self.clip,self.clip)
            z[:,i]=h
        return z+self.offset
def build(op,r,u,y,erase=False):
    return (Cascade if op[0]=='seq' else Model)(op,r,u,y,erase)
def fingerprint(op):
    return key(['seq',novel.topology(op[1])]) if op[0]=='seq' else shape(op)
def borrowed(lib,r,u,y):
    return {'use'+str(i):build(op,r,u,y) for i,op in lib}
def cross(r,u,y,lib,oldlib):
    values={};oldvalues={}
    for fold in [0,1,2,None]:
        hold=(np.arange(len(u))%3==fold) if fold is not None else np.zeros(len(u),dtype=bool)
        x=u[~hold];v=y[~hold]
        common=extra(r,x,v,[])
        extra_ops={'seq_'+name:['seq',nodes] for name,nodes in novel.propose(r,x,v).items()}
        new={k:build(op,r,x,v) for k,op in extra_ops.items()}
        before=borrowed(oldlib,r,x,v)
        used=borrowed(lib,r,x,v)
        all0={**common,**before}
        all1={**common,**new,**used}
        if fold is None:break
        losses={k:risk(m.rollout(u[hold]),y[hold])/3 for k,m in all1.items()}
        for k,v in losses.items():values[k]=values.get(k,0.)+v
        for k,m in all0.items():
            q=risk(m.rollout(u[hold]),y[hold])/3 if k in before else losses[k]
            oldvalues[k]=oldvalues.get(k,0.)+q
    for d in (values,oldvalues):
        for k in d:d[k]+=.004 if k in FIX or k.startswith('use') else .014
    return all1,values,all0,oldvalues

def score_op(op,r,u,y):
    cost=.004
    for fold in range(3):
        val=np.arange(len(u))%3==fold
        cost+=risk(build(op,r,u[~val],y[~val]).rollout(u[val]),y[val])/3
    return cost
def erase_model(m,r,u,y):
    a=deepcopy(m);a.erase=True
    b=build(m.op,r,u,y,True)
    fn=novel.features if m.op[0]=='seq' else (coupled if m.op[0]=='pair' else bank).features
    np.testing.assert_allclose(fn(m.op[1],u,True),fn(m.op[1],u.reshape(-1,1,2)).reshape(len(u),8,-1),atol=1.e-10)
    return a,b
class Agent:
    def __init__(self):
        self.old=prev.Agent()
        self.known=set();self.stored=[];self.lib=[];self.oldlib=[];self.index=0
    def train(self,r,u,y):
        w,opts,legacy,log21=self.old.update(r,u,y)
        models,values,menu22,base=cross(r,u,y,self.lib,self.oldlib)
        for d,ms in [(base,menu22),(values,models)]:
            d['previous']=float(w.value);ms['previous']=w.m
        pick=lambda fn:min([k for k in values if fn(k)],key=values.get)
        previous=min(base,key=base.get)
        name=pick(lambda k:True)
        no=pick(lambda k:not k.startswith('use'))
        local=pick(lambda k:k!= 'previous' and not k.startswith('use'))
        cand=old.select([q for q in legacy if q.action in old.LOCAL])
        newer=min((q for q in opts if q.action=='create'),key=lambda q:q.value)
        ctrl,cost=(cand.m,cand.score) if cand.score<=newer.value else (newer.m,newer.value)
        arms=dict(main=models[name],stage22=menu22[previous],stage21=w.m,blocked=models[no],
            cold=ctrl if cost<=values[local] else models[local],
            noseq=models[pick(lambda k:not k.startswith('seq_'))],
            fixed=models['fixed'],sysid=identify(u,y,r))
        created=lambda k:k not in FIX and k!='previous' and not k.startswith('use')
        choices={k:m.op for k,m in models.items() if created(k)}
        used={k:m.op for k,m in models.items() if k.startswith('use')}
        op={**choices,**used}.get(name)
        src=int(name[3:]) if name in used else -1
        shape0=fingerprint(op) if op else ''
        fresh=name in choices and shape0 not in self.known
        self.known.update(fingerprint(o) for o in choices.values())
        if op:
            arms['clear'],arms['instant']=erase_model(models[name],r,u,y)
        else:arms['clear']=arms['instant']=models[name]
        if src>=0:
            assert any(i==src and key(op)==key(o) for i,o in self.lib)
            method=dict(self.stored)[src]
            arms['same']=models[method]
        else:arms['same']=models[name]
        if created(previous):
            self.oldlib=(self.oldlib+[(self.index,json.loads(dump(menu22[previous].op)))])[-4:]
        if name in choices:
            self.lib=(self.lib+[(self.index,json.loads(dump(op)))])[-4:]
            self.stored=(self.stored+[(self.index,name)])[-4:]
        # Keep generator labels for a like-for-like from-scratch ablation only.
        prior=[q.m for q in legacy]+[q.m for q in opts]+[arms['sysid']]+[models[k] for k in FIX]
        prior.extend(m for k,m in menu22.items() if k.startswith('use'))
        prior.extend(models[k] for k in used)
        expanded=[models[k] for k in choices if not k.startswith('seq_')]
        log=dict(index=self.index,order=list(values),values=values,winner=name,choices=choices,existing=used,
                op=op,src=src,shape=shape0,fresh=fresh,memory=[(i,key(o)) for i,o in self.lib],
                baseline=previous,base_order=list(base),base_scores=base,legacy=w.data(),no=no,
                same=dict(self.stored).get(src,'') if src>=0 else '',paid=key([r,u,y]))
        self.index+=1
        return log,models,arms,prior,expanded
