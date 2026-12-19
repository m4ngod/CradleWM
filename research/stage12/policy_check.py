"""Operational gate diagnostic, separate from the locked inference families.
The program is written after C and before reading D. Only 16 review outcomes reach evaluate().
"""
from next_check import *
import useful
def run_gate(mode):
    folder=P/'results'/mode
    targets={(int(v['group']),int(v['device']),v['context'],v['arm']):float(v['mae']) for v in readroot(folder,'scores')}
    flags={(int(v['group']),int(v['device']),v['context']):v for v in readroot(folder,'flags')}
    keys=('closed','scratch','new_search','shuffled','random')
    selections=[]
    for g in range(16):
        q=json.loads((P/'private'/f'{mode}{g:02d}.json').read_text('utf8'))
        for r in q['logs']:
            a=r['review']
            keep,report=useful.evaluate(a['full'],r['base'],{k:np.array(a[k]) for k in keys},r['ry'])
            assert not keep or r['decision']['full']
            selections.append(dict(group=g,device=r['device'],context=r['context'],kind=r['kind'],kept=int(keep),**report))
    # Only after all switches are recorded can test performance be attached.
    for r in selections:
        idx=r['group'],r['device'],r['context']
        f=flags[idx]
        v=lambda k:targets[idx+(k,)]
        best=min(v(k) for k in (*keys,'old'))
        r.update(heldout=v('full') if r['kept'] else v('old'),nongated=v('full'),prior=v('old'),
              beats_simple=int(r['kept'] and v('full')<=.9*best and best-v('full')>=.05),
              counts_as_R=int(f['R'])*r['kept'],counts_as_strict=int(f['strict'])*r['kept'])
    write(folder,'policy',selections)
    for v in ['A','B','AB','C']:
        s=[r for r in selections if r['kind']=='transfer' and r['context'] in v]
        print(mode,v,len(s),*[sum(r[k] for r in s) for k in ('kept','beats_simple','counts_as_R','counts_as_strict')],
              *[round(np.mean([r[k] for r in s]),4) for k in ('heldout','nongated','prior')])
if __name__=='__main__':
    for m in sys.argv[1:]:run_gate(m)

