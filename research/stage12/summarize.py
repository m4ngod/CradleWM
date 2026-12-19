"""Human-readable summaries of the scored tables."""
from next_check import *
def report(root):
    def read(n):return readroot(root,n)
    for k in ('full','raw_uncalibrated','initial','cwm11','h','paired','oldop','oldgrammar','force','new_search','aligned','raw_pairedzero','raw_full','simpleop','rule11'):
        a=[(q['context'],round(float(q['mae']),4),round(float(q['hit'])*float(q['n']))) for q in read('means') if q['kind']=='transfer' and q['arm']==k]
        if a:print(k,a)
    for q in read('rates'):
        if q['kind']=='transfer': print(q['context'],*[q[k] for k in ('adopted_count','R_count','P_count','both_count','strict_count')])
    for lo,hi in [(0,8),(8,12),(12,14)]:
        a=[t for t in read('acquisition') if lo<=int(t['index'])<hi]
        print(lo,hi,sum(int(q['installed']) for q in a),*[round(np.mean([float(q[k]) for q in a]),4) for k in ('chosen','old','proposed','additive')])
    if (root/'policy.csv').exists():
        for c in ('A','B','AB','C'):
            a=[t for t in read('policy') if t['context'] in c and t['kind']=='transfer']
            print(c,*[sum(int(t[k]) for t in a) for k in ('kept','beats_simple','counts_as_R','counts_as_strict')],round(np.mean([float(t['heldout']) for t in a]),5))
if __name__=='__main__':
    for t in sys.argv[1:]:report(P/'results'/t)

