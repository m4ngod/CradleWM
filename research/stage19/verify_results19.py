"""Rebuild every main aggregate from the shipped visit tables."""
from score19 import *
from tempfile import TemporaryDirectory

if __name__=='__main__':
    import sys
    for kind in ('new','history'):
        base=P/'results'/kind
        rows=read(base/'scores.csv')
        locks=json.loads((base/'inputs.json').read_text())
        assert json.loads(json.dumps(verify(kind=='new')))==locks['locks']
        assert sha(P/'score19.py')==locks['scorer']
        assert sha(P/'evidence'/kind/'forecasts.lock')==locks['predictions']
        logs={}
        for r in rows:
            path=P/'evidence'/kind/r['policy']/r['stream']/'log.jsonl'
            if path not in logs:logs[path]=lines(path)
            d=logs[path][int(r['visit'])]
            assert d['n']==int(r['n']) and abs(d['paid']-100*float(r['cost']))<1.e-8
            assert d['decision']['key']==r['key'] and d['decision']['action']==r['action']
        if kind=='new':
            # Audit from the recorded order of source *roles*, independent
            # of sorting or the membership constants in the learner.
            visits={(r['policy'],r['stream'],int(r['visit'])):r for r in rows}
            for r in rows:
                if r['role']!='joint' or r['policy'] not in ('active','few'):
                    continue
                parents=[visits[r['policy'],r['stream'],int(i)]
                         for i in r['source'].split(',') if i]
                ok=(r['action']=='join' and
                    [t['role'] for t in parents]==['A','state','sensor','law'] and
                    all(t['located']=='1' for t in parents[1:]))
                assert int(r['joined'])==int(ok)
                assert int(r['join_win'])==int(ok)*win(float(r['cwm8']),
                        *(float(r[k]) for k in ('cold8','no_cross8','either8')))
            assert {r['stream'] for r in rows if r['policy']=='few' and
                    r['joined']=='1'}=={'d0','c1','c4','c6'}
        assert len(rows)==(1760 if kind=='new' else 820)
        with TemporaryDirectory(dir=P/'tmp') as t:
            out=Path(t)
            report([{k:v for k,v in r.items() if v!=''} for r in rows],out,kind)
            for file in out.glob('*.csv'):
                a,b=read(file),read(base/file.name)
                assert len(a)==len(b)
                for x,y in zip(a,b):
                    for key in x:
                        if x[key]!=y[key]:assert abs(float(x[key])-float(y[key]))<1e-10,(file,key)
        print('PASS',kind,len(rows))
    new=[r for r in read(P/'results/new/scores.csv') if r['policy']=='active']
    hold=read(P/'results/holdout.csv')
    assert len(hold)==len(new)==352
    assert {(r['stream'],r['visit'],r['action'],r['chain']) for r in new}=={
            (r['stream'],r['visit'],r['action'],r['chain']) for r in hold}
    assert sum(int(x['chain_both']) for x in hold)==0
    print('PASS main tables, acquisition links and holdout correspondence')

