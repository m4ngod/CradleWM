"""Evaluator-only alternative memory law and time-direction diagnostics."""
import numpy as np

def make(g):
    r=np.random.default_rng([450134,g])
    x=r.uniform(-1.,1.,(512,8,3))
    x[464:]=np.sign(x[464:])*abs(x[464:])**.6
    axis=int(r.integers(3))
    t=np.arange(8)
    # A transducer compares the responses at two delayed concentration peaks.
    a=np.exp(-.5*((t-r.uniform(.3,2.2))/r.uniform(.9,1.5))**2)
    b=np.exp(-.5*((t-r.uniform(4.8,6.8))/r.uniform(.9,1.5))**2)
    w=a-r.uniform(.7,1.3)*b
    w=w/np.linalg.norm(w)
    z=x[:,:,axis]@w
    y=r.choice([-1.,1.])*r.uniform(5.,7.)*np.tanh(r.uniform(1.8,3.2)*z+r.uniform(-.35,.35))
    return dict(name='echo',x=x,y=y,noise=r.normal(0,.35*np.sqrt(2),512)),axis,w

def reference(g,law):
    if law=='echo':return make(g)[1:]
    if law=='rotor':
        from challenge import worlds
        r=worlds._stream(g,3,1)
        r.choice([-1.,1.]);r.uniform(4.2,4.8)
        axis=r.permutation(3)[0]
        t=r.uniform(.65,.86)**np.arange(7,-1,-1)
        return int(axis),t/np.linalg.norm(t)
    raise ValueError(law)
