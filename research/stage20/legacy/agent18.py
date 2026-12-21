"""Agent sees only prior memory, observed resets, paid trajectories and an observation cap."""
from core18 import *

# The matched probes are uniform random sequences drawn once per protocol.
PILOTS=np.random.default_rng(18301).uniform(-1,1,(3,8,2))
K=5
LIM=4

def select(opts):
    identity=[q for q in opts if q.action=='keep' and q.cost<0]
    if identity:return best(identity)
    return best(opts)

def precheck(rows,u,y):
    # Decisions use only actual arrays, never the device or a task index.
    n=len(y)
    for b in rows:
        if len(b['u'])<n or not np.array_equal(np.array(b['u'])[:n],u):
            continue
        prev=np.array(b['y'])[:n]
        if deviation(y,prev)<.108:return 'match'
        if n>=2:
            m=Box.load(b['model'])
            if scale_probe(m.base,prev,y)[1]<.09 and deviation(prev,y)>.115:return 'scale'
        if n>=3 and deviation(y-prev,(y-prev).mean(0))<.105 and deviation(y,prev)>.155:
            return 'initial'
    return ''

class Agent:
    def __init__(self,mode='main'):
        self.rows=[]
        self.lex=[]
        self.mode=mode
        self.clock=0
    def record(self):
        return dict(rows=self.rows,lex=self.lex,mode=self.mode,clock=self.clock)
    @staticmethod
    def restore(raw):
        d=json.loads(raw)
        a=Agent(d['mode']);a.rows=d['rows'];a.lex=d['lex'];a.clock=d['clock']
        assert digest(a.record())==digest(d)
        return a
    def update(self,case):
        native=self.mode!='static'
        opts=case.menu(self.rows,self.lex,native)
        win=select(opts)
        current=self.clock
        inserts=[]
        new=[q for q in opts if q.action=='invent']
        old=[q for q in opts if q.action!='invent']
        if new:
            front=best(new)
            # Compete on validation. Permit a locally promising runner-up in the lexicon.
            if front.score<.997*min(q.score for q in case.new):
                self.lex.append(dict(op=front.m.op,id=current,hits=0,last=current))
                inserts.append(digest(front.m.op))
        if win.action=='reuse':
            for rec in self.lex:
                if rec['id']==win.src[0]:
                    rec['hits']+=1
                    rec['last']=current
        if len(self.lex)>LIM:
            self.lex.remove(min(self.lex,key=lambda z:(z['hits'],z['last'])))
        for b in self.rows:
            i=b['id']
            uses=[q for q in opts if i in q.src and q.action!='reuse']
            avoid=[q for q in opts if i not in q.src or q.action=='reuse']
            gain=max(0.,min(q.score for q in avoid)-min(q.score for q in uses))
            b['score']=.89*b['score']+min(.8,gain)
        if win.action!='keep':
            c=dict(id=current,model=win.m.record(),carrier=case.carrier.record(),
                   src=list(win.src),act=win.action,u=case.u[:3],y=case.y[:3],score=0.)
            if len(self.rows)==K:
                def priority(b):
                    dis=[]
                    for d in self.rows+[c]:
                        if d['id']==b['id']:continue
                        h=min(len(b['y']),len(d['y']))
                        dis.append(deviation(np.asarray(b['y'])[:h],np.asarray(d['y'])[:h]))
                    return (b['score']+.16*min(2.,min(dis)),b['id'])
                self.rows.remove(min(self.rows,key=priority))
            self.rows.append(c)
        self.clock+=1
        assert len(self.rows)<=K and len(self.lex)<=LIM
        return win,opts,inserts

def acquire(agent,measure,actions,cap,adaptive):
    # A paid request returns one full trace. No precomputed responses for later probes.
    r=measure(None)
    assert r.shape==(4,5)
    obs=[];checks=[]
    for i,u in enumerate(actions[:cap]):
        obs.append(measure(u))
        n=i+1
        if not adaptive or n not in (1,2,3,6) or n==cap:continue
        y=np.asarray(obs)
        if n<=3:
            reason=precheck(agent.rows,actions[:n],y)
            checks.append([n,reason])
            if reason:return Case(r,actions[:n],y),reason,checks
        else:
            case=Case(r,actions[:n],y)
            status=select(case.menu(agent.rows,agent.lex,True))
            checks.append([n,status.score])
            if status.score<.145:return case,'accurate',checks
    return Case(r,actions[:cap],np.array(obs)),'cap',checks

def controls(choices):
    local=[q for q in choices if q.action in ('fresh','invent')]
    intact=[q for q in choices if q.action=='keep']
    known=[q for q in choices if q.action not in ('invent','reuse')]
    return dict(cold=best(local),whole=select(intact or local),either=select(local+intact),
                no_cross=select([q for q in choices if q.action not in ('swap','join')]),
                no_reuse=select([q for q in choices if q.action!='reuse']),
                no_invent=select([q for q in choices if q.action!='invent']),
                frozen_menu=select(known))

