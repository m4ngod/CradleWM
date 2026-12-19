"""Cross-check the rank shortcut with direct subset fits on one group."""
import sys
from counts import (np,check,make,sites,expose,acquire,check_prefix,legacy,finish,
                    rank,pick,duel,weights,D,read)
def verify_one(d,rng):
    ii=sites.site_lists()['program']
    pool,sensor,rx,review,seen,done=expose(d,48)
    ids,y=acquire(pool,sensor,48)
    old,extra=legacy(pool,ids,y)
    alarm=check_prefix(pool,ids,y)[0]
    def context(x,ix):
        return next(sites.contexts(x,dict(test=ix)))[1]
    c=context(pool[ids],ii)
    ordered=rank(c,y);r=context(rx,ii)
    pending=[]
    for _ in range(12):
        keep=sorted(rng.choice(165,63,replace=False).tolist())
        sub=tuple(ii[i] for i in keep)
        exact=pick(context(pool[ids],sub),y)['grow']
        proxy=next(m for m in ordered if m.site in keep)
        a=proxy.call(r);b=exact.call(context(rx,sub))
        assert keep[exact.site]==proxy.site and np.allclose(a,b,atol=1.e-10,rtol=0)
        pending.append((a,b))
    incumbent,z=finish(old,extra,rx,review)
    assert all(duel(a,incumbent(rx),z)==duel(b,incumbent(rx),z) for a,b in pending)
    return len(pending)
if __name__=='__main__':
    check()
    rng=np.random.default_rng(985153)
    data=make(0)
    print('Direct fits verified:',sum(verify_one(d,rng) for role in ('source','target') for d in data[role]))
    w=weights(165,63)
    # Sequential sampling gives the same rank probabilities.
    residual=1.
    for i,v in enumerate(w):
        assert abs(v-residual*63/(165-i))<1.e-14
        residual*=1-63/(165-i)
    assert abs(residual)<1.e-14
    print('Rank weights agree with sequential sampling.')
