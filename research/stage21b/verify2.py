"""Verify event gates and intervals independently from stored tables. No simulator access."""
from base21 import *
from itertools import groupby
def strict(e,*v):return all(float(q)-e>=.05 and e<=.9*float(q) for q in v)
def audit(rows,tag,short=False):
    triples={}
    for q in rows:
        sid=q['stream'];rep=int(q['rep'])
        a=(sid,rep)
        k=q['role']
        if k not in 'CR':continue
        key0=lambda nm:float(q[nm+tag])
        e=key0('main')
        if k=='C':
            p=float(q['prior'])
            assert p<=float(q['best_fixed' if tag else 'fixed_best'])+1e-10
            b=bool(int(q['novel'])) and e<=float(q['threshold'])<p and strict(e,p,key0('clear'),key0('instant'))
            assert b==int(q['confirmed'])
        elif k=='R':
            idx=int(q['source'])
            b=idx==1 and strict(e,*[key0(n) for n in ['noreuse','stage21','cold','clear','instant']],q['best_fixed' if tag else 'fixed_best'])
            assert b==int(q['strict'])
        assert (a,k) not in triples
        triples[a,k]=int(b)
    return triples

def run():
    z=read(P/'results/full/scores.csv')
    out=audit(z,'8');assert len(out)==288
    for codes in ['ijkl','mn']:
        src=read(P/('results/full/streams_'+codes+'.csv'))
        for r in src:
            s,i=r['stream'],int(r['rep'])
            assert int(r['joint'])==out[(s,i),'C']*out[(s,i),'R']
        for r in read(P/('results/full/counts_'+codes+'.csv')):
            a=[q for q in src if q['panel'] in r['panel'] and r['rep'] in ('all',q['rep'])]
            dd={q['stream']:[p for p in a if p['stream']==q['stream']] for q in a}
            for k in ['confirmed','strict','joint','joint_active','wrong','off']:
                assert int(r[k])==sum(all(int(x[k]) for x in v) for v in dd.values())
            assert int(r['joint_same_shape'])==sum(all(int(x['joint']) for x in v) and len({x['shape'] for x in v})==1 for v in dd.values())
        sample=np.random.default_rng(211603).integers(0,8,(30000,len(codes),8))
        for v in read(P/('results/full/contrasts_'+codes+'.csv')):
            a=[r for r in z if r['role']==v['role'] and r['panel'] in codes]
            vals=np.array([mean(float(r['main8'])-float(r[v['control']+'8']) for r in a if r['stream']==c+str(g)) for c in codes for g in range(8)]).reshape(len(codes),8)
            estimates=np.mean([vals[i,sample[:,i]] for i in range(len(codes))],(0,2))
            lo,hi=np.percentile(estimates,[2.5/7,100-2.5/7])
            np.testing.assert_allclose([vals.mean(),lo,hi],[float(v[k]) for k in ['difference','lo','hi']],atol=1.e-12,rtol=0)
    for n in ('512','4096'):
        a=[v for v in read(P/'results/short.csv') if v['probes']==n]
        assert len(a)==96
        b=audit(a,'')
        for r in a:
            q=r['stream'],int(r['rep'])
            assert int(r['joint'])==(out[q,'C']*b[q,'R'] if r['role']=='R' else 0)
    a=read(P/'results/replication.csv');assert len(a)==144
    b=audit(a,'')
    for r in a:
        if r['role']=='R':
            q=r['stream'],int(r['rep'])
            assert int(r['joint'])==b[q,'C']*b[q,'R']
    print('Second study, budget probe, replication gates and 14 paired intervals verified.')
if __name__=='__main__':run()
