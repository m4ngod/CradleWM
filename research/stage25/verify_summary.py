"""Check aggregate identities without private archives."""
import csv,math,json,hashlib
from pathlib import Path
P=Path(__file__).parent
def read(name):return json.loads((P/name).read_text('utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)
for lock in ('protocol.lock','direction.lock'):
    for name,h in read(lock).items():assert digest(P/name)==h
assert [k for k,v in read('initial.lock').items() if read('protocol.lock')[k]!=v]==['frozen/shadow/legacy/graph19.py']
d=read('summary.json')
for letters,v in d.items():
    assert all(math.isfinite(x) for x in v.values())
    n=96*len(letters)
    for k in ('write','recover','verified','R_strict','R_plus','R_full','R_loop','R_fullplus'):
        close(round(v[k]*n),v[k]*n)
    assert v['verified']<=v['recover']<=v['write']
    assert v['R_full']<=v['R_strict']<=v['R_reuse']
    assert v['R_fullplus']<=v['R_plus']
    for mode,base,end in [('S','R_before','R_provided'),('SF','R_before','R_force'),('T','R_before','R_force'),('X','X_before','X_force')]:
        if base not in v:continue
        close(v[mode+'_coin'],(v[base]+v[end])/2)
        close(v[mode+'_none_free'],v[base]);close(v[mode+'_all_free'],v[end])
        for ctrl in ['random','active','legacy','cover','prior','coin','oracle','optimistic','predicted']:
            key=mode+'_'+ctrl
            close(v[key]+v[key+'_per_offer']/2,v[base])
            assert v[key]>=v[mode+'_oracle']-1e-12
            assert 0<=v[key+'_help_share']+v[key+'_harm_share']<=1+1e-12
        key=mode+'_active'
        close(v[key+'_save']+v[key+'_prevent'],v[key+'_correct'])
        assert v[key+'_correct']+v[key+'_hurt']<=v[key+'_flip']+1e-12
rows=list(csv.DictReader((P/'contrasts.csv').open()))
assert len(rows)==40
for row in rows:
    x=d[row['families']]
    close(float(row['delta']),x[row['baseline']]-x[row['method']])
    assert float(row['lower'])<=float(row['lo95'])<=float(row['hi95'])<=float(row['upper'])
q=read('direction.json')
assert len(q['contrasts'])==16
for v in q['contrasts']:
    z=q['means'][{'R':'R_abcdef','X':'X_abc'}[v['role']]]
    close(v['delta'],z[v['control']+'_'+v['rule']]-z['direct_'+v['rule']])
print('Passed 56 contrasts, all fixed-quota identities, event counts and design hashes.')
for name,h in read('replication.lock').items():assert digest(P/name)==h
z=read('replication.json')
assert len(z['contrasts'])==31
for row in z['contrasts']:
    v=z['means'][row['panel']]
    close(row['delta'],v[row['control']]-v[row['method']])
    assert row['lower']<=row['upper']
for letters,v in z['means'].items():
    n=96*len(letters)
    for k in ('loop','strict','plus','write'):close(v[k]*n,round(v[k]*n))
    for mode in ('T','M','U'):
        if mode+'_coin' not in v:continue
        k='R' if mode=='T' else 'M'
        close(v[mode+'_coin'],.5*(v[k+'0']+v[k+'1']))
        for method in ('random','legacy','coin','cover','active','oracle','prior','predicted'):
            label=mode+'_'+method
            close(v[label]+v[label+'_gain'],v[k+'0'])
            assert v[label]>=v[mode+'_oracle']-1e-12
            assert 0<=v[label+'_harm']+v[label+'_help']<=.50000001
print('Passed 31 replication comparisons. Total 87.')

diag=read('diagnosis.json')
mixed=z['means']['abc']
for tag,ref in [('quota_blind','M_coin'),('quota_observed','M_active'),('free_observed','M_active_free')]:
    close(diag[tag][0],mixed[ref])
close(diag['active_harm'][0],2*mixed['M_active_harm'])
for tag in ('quota','free'):
    close(diag[tag+'_across'][0]+diag[tag+'_within'][0],diag[tag+'_total'][0])
    close(diag[tag+'_blind'][0]-diag[tag+'_observed'][0],diag[tag+'_total'][0])
print('Destination decomposition verified.')
