"""Single learner. The owner of the experiment supplies only a meter and a
stream of unlabeled action pools. Only called measurements count as data.
"""
from control19 import *
from synth17 import structure
NEW=('graph','table','invent','tree')
LOCAL=NEW+('fresh',)
EDITS=('sensor','state','law')
COMPOSE=('swap','join')

def signature(q):
    m=q.m
    if m.op:
        if 'nodes' in m.op:return ['network',G.topology(m.op)]
        return ['register',shape(m.op)]
    if m.base.ex:return ['expr',[structure(e) for e in m.base.ex]]
    return None

def info(q):
    return dict(action=q.action,src=list(q.src),score=q.score,cost=q.cost,key=q.m.key(),
                op=digest(q.m.op) if q.m.op else '',shape=signature(q))

def controls(menu,w):
    reject=lambda fn:select([q for q in menu if not fn(q)])
    return dict(cold=reject(lambda q:q.action not in LOCAL),
                either=reject(lambda q:q.action not in LOCAL+('keep',)),
                no_new=reject(lambda q:q.action in NEW),no_reuse=reject(lambda q:q.action=='reuse'),
                no_cross=reject(lambda q:q.action in COMPOSE),
                no_graph=reject(lambda q:q.action in ('graph','table')),
                minus=reject(lambda q:q.action==w.action if w.action!='fresh' else False))

def trace_policy(seed):
    rnd=np.random.default_rng(seed)
    for _ in range(5):yield rnd.uniform(-1.,1.,(48,8,2))

def experiment(agent,measure,seed,mode='active',quota=12):
    """mode and quota change only for experimental controls, never by device.
    active and random stop by the same evidence; fixed modes replay allocations.
    """
    assert mode in ('active','random','fixed','uniform')
    r=measure(None)
    assert r.shape==(4,5) and 1<=quota<=12
    act=[];read=[];events=[]
    def buy(x):
        y=measure(x)
        assert y.shape==(8,5)
        act.append(x);read.append(y)
    def status():
        t=Case(r,np.asarray(act),np.asarray(read),agent.mode!='static')
        opts=t.menu(agent.rows,agent.lex,agent.mode!='static')
        return t,opts,select(opts)
    auto=mode in ('active','random')
    design=mode in ('active','fixed')
    pools=trace_policy(seed)
    reason='cap'
    for x in PILOTS[:quota]:
        buy(x)
        if auto and precheck(agent.rows,np.array(act),np.array(read))=='match':
            reason='repeat'
            break
    case,opts,w=status()
    while reason=='cap' and len(act)<quota:
        n=len(act)
        # A local explanation supported by paired calibration is challenged
        # with one new intervention. Failure resumes the normal search.
        pre=precheck(agent.rows,case.u[:3],case.y[:3])
        quick=(n==3 and pre in ('scale','initial') and w.action in EDITS)
        nxt=4 if quick else (6 if n<6 else 9 if n<9 else 12)
        count=min(nxt,quota)-n
        pool=next(pools)
        before=w
        candidates=sorted(opts,key=lambda v:v.value())
        # Distinct explanations first. Fill vacancies with competing fits.
        reps={}
        for q in candidates:
            reps.setdefault(q.action,q)
        reps=list(reps.values())
        committee=(reps+[q for q in candidates if all(q is not a for a in reps)])[:12]
        pred=np.asarray([q.m.rollout(pool) for q in committee])
        score=np.array([q.score for q in committee])
        selected,gain=choose(pool,case.u,pred,score,count)
        ids=selected if design else list(range(count))
        for j in ids:buy(pool[j])
        surprise=loss(before.m.rollout(pool[ids]),np.array(read[-count:]))
        case,opts,w=status()
        same=before.action==w.action and before.src==w.src
        if auto and case.n<quota:
            if quick and same and surprise<=max(.22,1.75*before.score):
                reason='confirmed'
            elif case.n>=6:
                tolerance=.14 if case.n==6 else .22
                if w.score<tolerance and surprise<max(1.8*tolerance,.16):
                    reason='predictable'
        events.append(dict(n=n,ids=ids,gain=gain,before=info(before),after=info(w),
                           panel=[q.action for q in committee],surprise=surprise,
                           changed=not same,stop=reason))
    pick,menu,added=agent.update(case)
    assert pick.m.key()==w.m.key()
    return case,pick,menu,added,events,reason

class CradleWM:
    def __init__(self,state=None):
        self.agent=Agent.restore(state) if state else Agent()
    def learn(self,measure,seed):
        self.case,self.pick,self.menu,self.added,self.events,self.reason=experiment(self.agent,measure,seed)
        return self.pick.m
    def save(self):
        return encode(self.agent.record())

