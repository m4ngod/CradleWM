"""Compile repeated, approved models into callable operators. No simulator imports."""
from itertools import permutations
from dataclasses import dataclass
from reuse import decode
from study9 import np,P,json
from synthesis import fit_head,unit,unary,pool
PERMS=list(permutations(range(3)))
@dataclass
class Op:
    program:object
    order:tuple
    mu:float
    sd:float
    votes:int
    def __call__(self,A):
        return (self.program(A[:,:,self.order])-self.mu)/self.sd

def compile_bank():
    # Compare executable functions on unlabeled random inputs. Never inspect names,
    # ground truth, test scores or training data. One vote per approved predictor.
    inputs=np.random.default_rng(812910).uniform(-1,1,(192,8,3))
    proposals=[]
    for group in range(12):
        for suite in ('composition','sealed9'):
            records=json.loads((P/'private'/f'{suite}_{group}.json').read_text())
            for row in records:
                if not next(m['replace'] for m in row['scores'] if m['arm']=='grow'):continue
                f=decode(row['info']['program'])
                z=np.stack([f(inputs[:,:,perm]) for perm in PERMS])
                proposals.append((f,z))
    V=unit(np.asarray([r[1] for r in proposals]))
    n=len(V)
    C=abs(V[:,0]@V.reshape(n*6,-1).T).reshape(n,n,6).max(-1)
    chosen=[];left=set(range(n))
    while left:
        i=max(sorted(left),key=lambda t:sum(C[t,u]>.9999999 for u in left))
        copies={u for u in left if C[i,u]>.9999999}
        if len(copies)<2:break
        chosen.append((i,len(copies)));left-=copies
    library=[]
    for i,count in chosen[:8]:
        f,z=proposals[i]
        keep=[]
        for k,perm in enumerate(PERMS):
            if any(abs(V[i,k]@V[i,l])>.9999999 for l in keep):continue
            keep.append(k)
            library.append(Op(f,perm,float(z[0].mean()),float(z[0].std()),count))
    assert library
    return library,len(proposals),[v for i,v in chosen[:8]]

def matrix(A,ops,twist=False):
    extra=pool(A.transpose(2,0,1)).reshape(18,len(A))
    if twist:
        Q=np.linalg.qr(np.random.default_rng(69174).normal(size=(3,3)))[0]
        A=A@Q
    z=np.stack([op(A) for op in ops])
    # Single-channel summaries are available as partners in every condition.
    return np.vstack([z,extra])

def features(x,library,twist=False,static=False):
    z=matrix(x,library,twist)
    if static:return z.T,[('base',i) for i in range(len(z))]
    n=len(library)
    left,right=np.triu_indices(len(z))
    keep=left<n
    left=left[keep];right=right[keep]
    blocks=[z];names=[('base',i) for i in range(len(z))]
    for name,op in [('mul',np.multiply),('sum',np.add),('diff',np.subtract)]:
        v=op(z[left],z[right])
        blocks.extend([v,abs(v),np.tanh(v)])
        for label in ('id','abs','tanh'):
            names.extend([(name,label,int(i),int(j)) for i,j in zip(left,right)])
    # Compose within the program, by substituting a transformed input stream.
    for op in ('delta','acc','lag','abs','sq','tanh','smooth'):
        for j in range(3):
            X=x.copy()
            X[:,:,j]=unary(op,X[:,:,j])
            blocks.append(matrix(X,library,twist)[:n])
            names.extend([('bind',op,j,i) for i in range(n)])
    return np.vstack(blocks).T,names
@dataclass
class Rewritten:
    library:list
    model:object
    twist:bool
    static:bool
    def __call__(self,x):
        F,_=features(x,self.library,self.twist,self.static)
        V=F[:,self.model.trees]
        m=self.model
        Z=(V-m.mean)/m.scale
        if m.knots is not None:Z=np.column_stack([Z,np.maximum(0.,Z-m.knots)])
        return m.bias+Z@m.coefs
def expand(x,y,library,twist=False,static=False):
    F,names=features(x,library,twist,static)
    sizes=[1 if t[0]=='base' else 3 for t in names]
    m=fit_head(F,list(range(len(names))),y,sizes)
    return Rewritten(library,m,twist,static),[names[i] for i in m.trees],len(names)
if __name__=='__main__':
    lib,n,votes=compile_bank()
    print('accepted, templates, variants',n,votes,len(lib))
    for op in lib:
        if op.order==(0,1,2):print(op.votes,op.program.export().get('trees'))
