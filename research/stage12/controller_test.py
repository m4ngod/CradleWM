"""Replay a deterministic subset through the stricter deployable controller."""
from controller12 import prepare,learn_pair
from next_check import *
def test(mode,g):
    root=P/'results'/mode
    table=readroot(root,'policy')
    devices=new_devices(g,mode)
    G=g+(16 if mode=='C' else 32)
    graph=json.loads((root/'operators.json').read_text('utf8'))[g]
    d=[lex.Primitive(t) for t in graph['devices']]
    n=0
    for c in [1,2]:
        pairs=[]
        for i in range(8):
            x,e,y=data(devices[i][c],G,i,c)
            pairs.append((d[i],x[:48],y))
        a,b=learn_pair(pairs)
        assert lex.fingerprint(a.export())==lex.fingerprint(graph['rules'][c-1]['full'])
        assert lex.fingerprint(b.export())==lex.fingerprint(graph['rules'][c-1]['shuffled'])
        for j in [g%4,5]:
            i=j+8;fn=devices[i][c]
            x,e,y=data(fn,G,i,c)
            finish=prepare(a,b,d[i],x[:48],y,x[48:64])
            z=fn(x[48:64])+e[48:]
            pred,ok,report=finish(z)
            try:finish(z)
            except RuntimeError:pass
            else:raise AssertionError('Review consumed twice.')
            ref=next(q for q in table if int(q['group'])==g and int(q['device'])==j and q['context']=='AB'[c-1])
            assert int(ref['kept'])==int(ok)
            assert abs(mae(pred(x[64:]),fn(x[64:]))-float(ref['heldout']))<1.e-9
            n+=1
    return n
if __name__=='__main__':print('Verified',sum(test(s,g) for s in sys.argv[1:] for g in [0,7]),'controller outcomes')

