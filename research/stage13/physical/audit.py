"""Replay saved continuous rules without fitting and independently check their execution."""
from .follow import *
def read(n):
    with (P/(n+'.csv')).open(newline='') as f:return list(csv.DictReader(f))
def near(x,y):np.testing.assert_allclose(x,y,atol=1.e-9,rtol=1.e-9)
def evaluate(obj,X):
    kind=obj['kind']
    if kind=='static':return search.instant(obj['static'],X)
    if kind=='linear':
        a=np.array(obj['feedback']);n=len(a)
        A=np.zeros((n,n));A[0]=a;A[1:,:-1]=np.eye(n-1)
        assert np.max(abs(np.linalg.eigvals(A)))<.98+1e-10
        z=np.zeros((n,len(X)))
        for x in X.T:
            z=A@z;z[0]+=x
        return np.array(obj['readout'][:-1])@z+obj['readout'][-1]
    return replay_tree(obj['tree'],X)[:,-1]

def replay_tree(t,X):
    h=np.zeros(len(X));out=[]
    def op(j,x,y):
        if j==0:return x+y
        if j==1:return x-y
        if j==2:return y-x
        if j==3:return x*y
        if j==4:return np.minimum(x,y)
        if j==5:return np.maximum(x,y)
        raise AssertionError(j)
    for u in X.T:
        leaves=[(u*.25,h,np.zeros(len(X)))[k]+v for k,v in zip(t['terms'],t['bias'])]
        y=op(t['ops'][0],leaves[0],leaves[1])
        h=np.maximum(-2,np.minimum(2,op(t['ops'][1],y,leaves[2])))
        out.append(h*t['gain']+t['intercept'])
    return np.stack(out,axis=1)

def replay(r,X):
    if r['memory']:return replay_tree(r['program'],X)
    return search.instant(r['plain'],X.reshape(-1,1)).reshape(X.shape)

def verify(name):
    records=json.loads((P/(name+'.json')).read_text())
    score=read(name+'_scores')
    tab={(q['family'],int(q['group']),q['probe'],q['method']):q for q in score}
    steps={(q['family'],int(q['group'])):q for q in read(name+'_steps')}
    assert len(records)==(3 if name=='primary' else 2)
    count=0
    for fam,group in records.items():
        assert len(group)==16
        for i,r in enumerate(group):
            fn=plant(fam,i)
            a=min(r['static_mae'],r['erased_mae'])
            assert r['memory']==(r['heldout_mae']+.05<=a and r['heldout_mae']<=.9*a)
            for probe,X in test(fam,i).items():
                y=fn(X);h=replay(r,X);ref=tab[fam,i,probe,'learned']
                near(abs(y[:,-1]-h[:,-1]).mean(),float(ref['mae']))
                near(np.mean((y[:,-1]-h[:,-1])**2)**.5,float(ref['rmse']))
                if probe=='long':
                    v=transition(fam,i,y,h)
                    assert all(str(v[k])==s for k,s in steps[fam,i].items())
                    assert v['hold']+v['updates']+v['ambiguous']==256*127
                count+=1
    for a in read(name+'_means'):
        ids=[tab[a['family'],i,a['probe'],a['method']] for i in range(16)]
        near(float(a['mae']),np.mean([float(q['mae']) for q in ids]))
    print(name,count,'independent trace checks')
def followup():
    scores=read('follow_scores')
    catalog=json.loads((P/'follow_catalog.json').read_text())
    assert len(scores)==len(catalog)==96
    delayed=read('follow_challenge')
    assert len(delayed)==32*3*3
    for q,r in zip(catalog,scores):
        fam=q['family'];i=q['group'];obj=q['record']
        assert r['family']==fam and int(r['group'])==i
        X=long_test(fam,i);y=device(fam,i)(X)[:,-1]
        chosen=obj['pool'][obj['selected']]
        near(np.mean(abs(y-evaluate(chosen,X))),float(r['learned']))
        assert chosen['order']==int(r['order'])
        if fam=='slot':
            archived,points=extra(obj['old'],i,batch(fam,i),device(fam,i))
            assert archived==obj['challenge']
            rows=[t for t in delayed if int(t['group'])==i]
            for a,b in zip(rows,points):
                near(float(a['mae']),b['mae']);assert int(a['changes'])==b['changes']
    print('follow-up',len(catalog),'rules and',len(delayed),'challenge decisions checked')
if __name__=='__main__':
    check(True)
    assert digest(['adaptive.py','follow.py','FOLLOW.md','exam.json'])==json.loads((P/'follow.lock').read_text())
    verify('primary');verify('bonus')
    followup()

