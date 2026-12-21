from base20 import *
from learner20 import *
from independent import fit as sidfit
import importlib
def job(key):
    c,g=key
    devs=importlib.import_module('past.panel_'+c).make(g)
    keys=[0,1,6,7]
    sd([2019,ord(c),g]).shuffle(keys)
    a=CradleWM()
    for k in keys:
        a.learn(*measure(devs[k],[2018,ord(c),g,k],12))
    u=sd([203132,ord(c),g]).uniform(-1,1,(256,8,2))
    truth=devs[9](u)
    r,act,y=measure(devs[9],[2018,ord(c),g,9],3)
    t=a.learn(r,act,y)
    target=(keys.index(0),keys.index(1))
    names=['stage19','cold','single','direct','rewire','narrow']
    arms=[t]+[a.ctrl[z] for z in names]+[sidfit(act,y,r)]
    vals=[mae(m.rollout(u)[:,-1],truth) for m in arms]
    return t.name,t.src==target,a.ctrl['single'].name,vals
if __name__=='__main__':
    import collections
    with ProcessPoolExecutor(10) as p:
        res=list(p.map(job,[(c,g) for c in 'abcd' for g in range(8)]))
    print('ours stage19 cold single direct rewire narrow sysid')
    for j in range(5):
        sel=res[j*8:j*8+8] if j!=4 else res
        print('abcd*'[j],collections.Counter((r[0],r[1]) for r in sel),collections.Counter(r[2] for r in sel),np.mean([r[-1] for r in sel],0).round(4))
