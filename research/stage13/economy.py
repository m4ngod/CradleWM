"""Descriptive replay of knowledge prices. Equal executable capacity of three.
Check whether the independent diagnostic key and the original 40-response matches agree.
If any mismatch exists this simplified replay is invalid, so abort rather than score it.
"""
from analysis13 import *
from value import Store
class DiscountOnly(Store):
    def utility(self,k,t):
        last,n,count,cost=self.records[k]
        return count*.94**(t-last),last
class Key:
    def __init__(self,hash):self.code=hash
    def address(self):return self.code

def replay():
    rows=read('events')
    by={(int(r['group']),r['scheme'],int(r['round']),r['method']):r for r in rows}
    results=[];groups=[]
    for scheme in ('change','uniform'):
        for g in range(16):
            pool={'frequency':Store('frequency'),'recent':Store('recent'),'value':Store('value'),'discount':DiscountOnly('discount')}
            def dig(t):return by[g,scheme,t,'empty']['program']
            keys={dig(t) for t in range(120)}
            bills={m:[] for m in [*pool,'skip']}
            for t in range(120):
                paid=int(by[g,scheme,t,'empty']['calls'])-40
                bills['skip'].append(paid)
                key=dig(t)
                for name,p in pool.items():
                    hit=key in p.active
                    cost=40+(0 if hit else paid)
                    if name!='discount':
                        actual=by[g,scheme,t,name]
                        assert int(actual['calls'])==cost and int(actual['hit'])==int(hit)
                        assert actual['program']==key
                    p.record(Key(key),0 if hit else paid,t)
                    bills[name].append(cost)
            groups.append(dict(scheme=scheme,group=g,addresses=len(keys),**{k:np.mean(v) for k,v in bills.items()}))
        for arm in ('recent','frequency','discount','skip'):
            a=[r for r in groups if r['scheme']==scheme]
            q=contrast([r['value'] for r in a],[r[arm] for r in a],8,131113)
            results.append(dict(scheme=scheme,against=arm,**q))
            print(scheme,arm,*(round(float(q[k]),3) for k in ['left','right','delta','lo','hi']))
    for name,a in [('economy',groups),('econ_comparisons',results)]:
        if (R/(name+'.csv')).exists():
            stored=read(name)
            assert len(stored)==len(a)
            for row,ref in zip(a,stored):
                for k,s in row.items():
                    if str(s)!=ref[k]:assert abs(float(s)-float(ref[k]))<1.e-9
        else:write(R/(name+'.csv'),a)
if __name__=='__main__':replay()
