"""Verify the Stage 24 summary from the compact per-visit evidence, without fitting."""
import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    with (p/(sys.argv[1] if len(sys.argv)>1 else 'rescored')/f).open(encoding='utf8',newline='') as s:return list(csv.DictReader(s))
def margin(a,*b):return a<=min(min(b)-.05,.9*min(b))
def main():
    if not __debug__:raise ValueError('Assertions disabled')
    for n in ('design','study','analysis'):
        for f,h in json.loads((p/(n+'.lock')).read_text('utf8')).items():
            assert sha(p/f)==h,f
    rows=read('scores.csv')
    assert len(rows)==288
    R={(d['setting'],int(d['acq']),d['role']):d for d in rows}
    assert len(R)==288
    rec=p/'records'
    if not rec.exists():rec=p/'forecasts'
    seals=json.loads((rec/'forecast.lock').read_text('utf8'))
    assert len(seals)==72
    for fn,h in seals.items():assert sha(rec/fn)==h
    for (s,i,role),d in R.items():
        log=json.loads((rec/(s+'_'+str(i)+'.json')).read_text('utf8'))
        test=log['S']['policy']['active']
        write=(test['gain']>.02 and test['z']>1.645)
        assert write==test['write']==bool(int(d['write']))
        assert d['memory']==test['record']
        a=float(d['active8'])
        def beat(*names):return margin(a,*[float(d[k]) for k in names])
        def eq(k,b):assert bool(int(d[k]))==b,(s,i,k)
        if role=='S':
            L=float(d['L'])
            prior=min(float(d['opt'+str(j)+'8']) for j in range(6))
            eq('correct',write and beat('before8'))
            internal=write and prior>L>=a and beat('old_min','clear8','refit8')
            eq('discover',internal)
            external=internal and float(d['ex_min'])>L and beat('ex_min')
            eq('external',external)
            good=write and float(d['peak'])<50 and min(float(d['r2']),float(d['within']))>=.8
            eq('recover',good)
            eq('verified',external and good)
        else:
            c=log[role]['choices']['active']
            use=write and c['taken']
            if use:assert c['used']==d['memory']
            first=R[s,i,'S']
            eq('reuse',use)
            eq('loop',use and int(first['correct'])==1 and beat('cold8','before8'))
            strict=use and beat('cold8','before8','clear8','refit8','forced8')
            eq('strict',strict)
            eq('full',strict and bool(int(first['verified'])))
    rng=np.random.default_rng(240900)
    draws=rng.integers(0,8,(30000,3,8))
    for q in read('primary.csv'):
        def vals(name):
            x=np.array([float(R[c+str(i),j,k][name+'8']) for c in 'abc' for i in range(8) for j in range(3) for k in q['roles']])
            return x.reshape(3,8,-1).mean(-1)
        a,b=vals('active'),vals(q['vs'])
        d=a-b
        resample=sum(d[j][draws[:,j]].mean(-1) for j in range(3))/3
        lo,hi=np.quantile(resample,[.025/8,1-.025/8])
        np.testing.assert_allclose([a.mean(),b.mean(),d.mean(),lo,hi],[float(q[n]) for n in ('active','ref','delta','low','high')],atol=1e-12)
        assert int(q['passed'])==int(hi<0 and (q['roles']!='SRD' or max(d.mean(1))<=0))
    print('Verified the three locks, 72 records, 288 visits, transfer gates and eight paired contrasts.')
if __name__=='__main__':main()
