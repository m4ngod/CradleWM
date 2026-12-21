"""One real trace through the H interface, then recall with and without reassembly."""
from joint15 import setup_h
from run15 import Meter,assess
from cradle15 import Memory,learn
from transfer15 import assemble,recall,exam_g
import numpy as np


def main():
    origins,cases=setup_h(0)
    order=np.random.default_rng([150088,0])
    def seed():
        return int(order.integers(0,2**62))
    memory=Memory()
    reports=[]
    for i in order.permutation(12).tolist():
        w,d=learn(Meter(origins[i],seed(),192),seed=seed(),budget=192)
        memory=memory.remember(d)
        reports.append(d)
    memory=Memory.loads(memory.dumps())
    print(len(memory.history),"sources reloaded,",len(memory.direct.library()),"operations")
    for i in order.permutation(40).tolist():
        suite,j,name,t,cb=cases[i]
        w,d=learn(Meter(cb,seed(),48),seed=seed(),memory=memory)
        b=seed()
        reports.append(d)
        if j==8:
            print(name,t,"=>",d["choice"],d["changed"],"MAE8",round(assess(cb,[b],dict(m=w))["m8"],4))
    # The evaluator constructs the joint change. Only measured endpoints enter recall.
    whole,parts,_=assemble(reports)
    fn=exam_g.make(16)[0][1]
    offset=fn(np.empty((1,0,2)))
    for flags in [(0,1,1),(1,0,1),(1,1,0),(1,1,1)]:
        cb=lambda u:fn(u,*flags)-offset
        seed2=sum(i*v for i,v in zip((4,2,1),flags))
        models={tag:recall(Meter(cb,seed2,6),items,seed=seed2+10)
                for tag,items in (("whole",whole),("parts",parts))}
        scores=assess(cb,[seed2],models)
        print(flags,"six probes, whole vs parts",round(scores["whole8"],4),round(scores["parts8"],4))


if __name__=="__main__":
    main()

