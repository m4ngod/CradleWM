"""Development fixtures only. No formal seeds or task definitions are imported."""
from run import *
def make_dev(i):
    def op(a,b):return 4*np.sin(3*a+1.7*b+i*.35)
    def src(x):return op(x[:,-1,0],x[:,-1,1])
    def target(x):return .75*op(x[:,2,0],x[:,4,2])-.5*op(x[:,-1,2],x[:,7,1])
    return src,target
if __name__=='__main__':
    g=120011
    lib=lex.Language()
    demos=[(fit_source(make_dev(i)[0],g,i,lib,True),make_dev(i)[1]) for i in range(8)]
    r,p=train(demos,g,1)
    src,target=make_dev(8)
    d=fit_source(src,g,8,lib,False)
    x,e,y=data(target,g,8,1)
    f=forecast(d,demos[2][0],r,p,x[:48],y,x[48:64])
    v,info=f(target(x[48:64])+e[48:])
    print(len(encode(info)),len(v))
    print([rw.describe(t) for t in r['full'].trees])
    print([(k,round(mae(fn(x[64:]),target(x[64:])),3)) for k,fn in v.items() if k in ('full','cwm11','h_all','paired','closed')])
    op=d['models']['chosen']
    mat=rw.matrix(op,x[:9])
    assert np.allclose(mat,np.stack([rw.term(op,x[:9],t) for t in rw.vocab()],1))
    print('All',len(rw.vocab()),'port and trace values match.')

