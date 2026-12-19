"""Independent accounting and executable context checks for the follow-up."""
from follow.study import *
from collections import Counter

def verify_b():
    check()
    assert (D/'fresh.py').read_text('utf8').replace('16 <= g < 48','0 <= g < 16').replace('outside 16..47','outside 0..15')==(P/'exam'/'__init__.py').read_text('utf8')
    with (P/'results/b_objects.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    z={(int(v['group']),v['family'],v['role'],v['arm']):v for v in rows}
    assert len(rows)==len(z)==32*5*18
    counts=Counter()
    for g in range(16,48):
        logs=json.loads((P/'private'/f'follow{g}.json').read_text('utf8'))['logs']
        at={(k['family'],k['role']):k for k in logs}
        for j,(family,kind,src,dst) in enumerate(fresh.make(g)):
            if kind not in ('recombine','joint','null'):continue
            for role,fn in [('source',src),('target',dst)]:
                h=at[family,role]
                rng=np.random.default_rng([11734016,g,j,int(role=='target')])
                X=rng.uniform(-1,1,(464,8,3));noise=rng.normal(0,.35*np.sqrt(2),208)
                x=X[:48];tx=X[208:];rx=X[192:208];y=fn(x)+noise[:48];ry=fn(rx)+noise[192:]
                assert np.allclose(ry,h['review'])
                p={k:np.array(v) for k,v in h['offers'].items()}
                base=p['old'] if incumbent.duel(p['old'],np.zeros(16),ry) else np.zeros(16)
                def r(k):return z[g,family,role,k]
                for key,v in p.items():
                    assert incumbent.duel(v,base,ry)==h['wins'][key]==bool(int(r(key)['admit']))
                    if not h['wins'][key]:assert r(key)['hash']==r('old')['hash']
                m=invent.Rule.load(h['graph'])
                def replay(k,q):
                    assert np.allclose(p[k],q.predict(rx))
                    if h['wins'][k]:
                        assert abs(float(r(k)['mae'])-abs(q.predict(tx)-fn(tx)).mean())<1e-9
                replay('open',m);replay('serial',invent.Rule.load(h['serial']));replay('houdini',houdini.restore(h['h']))
                assert r('auto')['hash']==r('open' if h['auto_graph'] else 'serial')['hash']
                if kind=='null':
                    assert all(not int(r(k)['nonzero']) for k in p)
                    continue
                counts[role+'-auto-graph']+=h['auto_graph']
                counts[role+'-won-outside']+=int(h['wins']['open'] and not h['gate']['propose'])
                if role=='source':
                    e=derive.propose(m,x,y) if h['wins']['open'] else None
                    assert json.loads(dump(e))==h['edit']
                else:
                    replay('h_reuse',houdini.restore(h['h_reuse']))
                    assert (e is not None)==h['available']
                    if e is None:
                        assert all(r(k)['hash']==r('open')['hash'] for k in ('induced','closed','random'))
                        continue
                    counts['available']+=1;counts['fork']+=e['fork']
                    for k in ('induced','closed','random'):
                        q=derive.install(e,m,x,y,k)
                        replay(k,q)
                        assert q.export()['programs']==h[k]['programs']
                    if h['wins']['induced']:
                        counts['used']+=1
                        counts['admitted_fork']+=e['fork']
                        a=lambda k:float(r(k)['mae'])
                        counts['beats_closed_and_random_and_open']+=int(a('induced')<min(a('closed'),a('random'),a('open'))-1.e-9)
    print(dict(counts))
    (P/'results/b_check.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
if __name__=='__main__':verify_b()

