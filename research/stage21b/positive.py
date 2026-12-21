"""Pre-specified positive control, written after the learner. Exact operator families are in its language.
No hidden variables are supplied at training. Never pool these with the unfamiliar primary suite."""
from gradeb import *
import generate,gradeb
CODES='pq'

def equation(c,g):
    rng=np.random.default_rng([211527,ord(c),g])
    angle=rng.uniform(-np.pi,np.pi)
    scale=rng.uniform(.32,.70)
    rate=rng.uniform(.58,.93)
    proj=np.array([np.cos(angle),np.sin(angle)])
    def states(u):
        z=np.zeros(len(u))
        for x in (u@proj).T:
            if c=='p':
                z=np.where(x>scale,1-z,z)
            else:
                z=np.where(x>scale,1.,rate*z)
        return z
    return states

def suite(c,g):
    trigger=equation(c,g)
    rng=np.random.default_rng([211528,ord(c),g])
    def device(kind):
        w=np.linalg.qr(rng.normal(size=(5,5)))[0].T
        def readout(u):
            n,t=u.shape[:2]
            if not t:return np.zeros((n,5))
            a,b=u[:,-1].T
            if kind in 'CR':
                z=trigger(u)
                x=np.column_stack([a,b,z,z*a,z*b])*[1.,1.,4.4,.84,.84]
            elif kind=='A':
                z=np.zeros(n)
                for v in u[:,:,0].T:z=.53*z+v
                x=np.column_stack([a,b,z,z*a,z*b])*[1.3,1.3,2.35,.9,.9]
            elif kind=='D':
                z=np.zeros(n)
                for v in u[:,:,1].T:z=np.clip(z+.68*v,-.83,.83)
                x=np.column_stack([a,b,z,z*a,z*b])*[1.3,1.3,3.4,1.,1.]
            else:
                z=np.zeros(n)
                for v in u.sum(2).T:z=.57*z+np.sin(2.2*v)
                x=np.column_stack([a,b,z,z*a,z*b])*[1.3,1.3,1.98,.85,.85]
            return x@w
        return readout
    systems=[device(k) for k in 'ACDRN']
    order=[0,1,2,*np.random.default_rng([211500,ord(c),g]).permutation([3,4])]
    return [('ACDRN'[i],systems[i]) for i in order]

def collect(job):
    generate.sequence=suite
    return run(job)
def assess(job):
    gradeb.sequence=suite
    return grade(job)
def main(root,out,n):
    launch(root,n,collect,CODES)
    score(root,out,n,assess,CODES)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),int(sys.argv[3]))
