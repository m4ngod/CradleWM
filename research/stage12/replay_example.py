"""A standalone example at a fixed, unselected index. No refit or simulator download."""
from run import *
from exam import make
def show(g=0,j=0,c=1):
    result=json.loads((P/'results/operators.json').read_text('utf8'))[g]
    i=8+j
    symbol=lex.Primitive(result['devices'][i])
    R=rw.Rewrite(**result['rules'][c-1]['full'])
    print('Program',lex.fingerprint(R.export())[:16],'operation',symbol.id[:16])
    for w,t in zip(R.weights,R.trees):print(f'{w:+.5f}',rw.describe(t))
    print('constant',R.bias)
    sensor=make(g)[i][c]
    x,e,y=data(sensor,g,i,c)
    test=x[64:];truth=sensor(test)
    raw=mae(R.run(symbol,test),truth)
    adjusted=mae(R.calibrate(symbol,x[:48],y)(test),truth)
    print('MAE before any target labels, and after affine fit:',raw,adjusted)
    with (P/'results/scores.csv').open('r',encoding='utf8',newline='') as f:
        z={r['arm']:float(r['mae']) for r in csv.DictReader(f) if int(r['group'])==g and int(r['device'])==j and r['context']=='ABC'[c-1]}
    assert abs(raw-z['raw_uncalibrated'])<1.e-8 and abs(adjusted-z['raw_full'])<1.e-8
    print('After independent review:',z['full'])
if __name__=='__main__':show()

