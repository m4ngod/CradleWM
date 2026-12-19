"""Publication step for the primary auxiliary counts. Preserve all frozen code."""
from study import check,read
from runtime import P,dump,np
import csv,shutil
def format_tables():
    check()
    p=P/'out/pairs.csv';q=P/'out/portability.csv'
    def load(p):
        with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
    rows=load(p)
    if 'preference' in rows[0]:return
    shutil.copyfile(p,P/'private/intervals_as_run.csv')
    shutil.copyfile(q,P/'private/bank_indices_as_run.csv')
    for r in rows:
        if r['metric']=='recovery':
            r['wins'],r['losses']=r['losses'],r['wins']
        r['preference']='higher' if r['metric']=='recovery' else 'lower'
    D=read();provenance=[]
    for role in ('target','altered'):
        cases=[r for r in D if r['role']==role and r['cost']==40]
        provenance.append(dict(role=role,n=len(cases),
            source_slot_present=sum(r['available'] for r in cases),
            same_slot_used=sum(r.get('matched',0) for r in cases),
            corresponding_law_in_bank=sum(r['available'] for r in cases) if role=='target' else 0,
            corresponding_law_used=sum(r.get('matched',0) for r in cases) if role=='target' else 0,
            all_uses=sum(r['meta']['used']['memory'] for r in cases)))
    dump('portability.csv',provenance)
    dump('pairs.csv',rows)
if __name__=='__main__':format_tables()
