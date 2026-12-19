"""Recompute statistical contrasts, stronger margins, and executable program predictions."""
from last.study import *
from verify import compare
import tempfile
def readroot(root,name):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def check_mode(mode):
    check(mode)
    root=P/'results'/mode
    def file(name):return readroot(root,name)
    rows=file('scores');src=file('acquisition')
    table={(int(v['group']),int(v['device']),v['context'],v['arm']):v for v in rows}
    for q in rows:q.update(group=int(q['group']),device=int(q['device']))
    with tempfile.TemporaryDirectory(dir=P/'tmp') as d:
        res=stats.analyze(rows,Path(d))
        for k,v in res.items():compare(v,file(k))
    compare(secondary(rows),file('extra'))
    allrules=json.loads((root/'operators.json').read_text('utf8'))
    count=0;insertions=0;extra=[];num=0
    for g,lib in enumerate(allrules):
        env=new_devices(g,mode)
        assert g==lib['group'] and lib['commit']==lex.fingerprint(lib['rules'])
        snapshot=lex.Language()
        for a,p in enumerate(lib['devices']):
            op=lex.Primitive(p)
            t=src[g*14+a]
            assert op.id==t['op']
            if int(t['installed']):snapshot.add(op);insertions+=1
            assert snapshot.check()==lib['history'][a]['state']
            if a<8:continue
            i=a-8
            offset=64
            for c in (1,2,3):
                k='ABC'[c-1]
                G=model.load(lib['rules'][c-1]['full'])
                sensor=env[a][c];x,eps,y=data(sensor,g+offset,a,c)
                fn=G.calibrate(op,x[:48],y)
                assert abs(mae(fn(x[64:]),sensor(x[64:]))-float(table[g,i,k,'raw_full']['mae']))<1e-9
                assert abs(mae(G.run(op,x[64:]),sensor(x[64:]))-float(table[g,i,k,'raw_uncalibrated']['mae']))<1e-9
                if int(table[g,i,k,'full']['adopted']):
                    assert table[g,i,k,'full']['prediction']==table[g,i,k,'raw_full']['prediction']
                else:assert table[g,i,k,'full']['prediction']==table[g,i,k,'old']['prediction']
                count+=1
    for q in res['flags']:
        if q['kind']!='transfer' or q['context']=='C':continue
        group=q['group'];device=q['device'];context=q['context']
        if q['P']:assert int(src[group*14+device+8]['installed'])
        strong=min([q['strict_mae']]+[float(table[group,device,context,t]['mae']) for t in ('previous','unsorted','new_search','aligned')])
        ok=int(q['strict'] and q['full_mae']<=.90*strong and strong-q['full_mae']>=.05)
        num+=ok
        extra.append(dict(group=group,device=device,context=context,best=strong,full=q['full_mae'],extra=ok))
    print(mode,'verified',len(rows),'records',count,'forecasts',insertions,'vocabulary entries',num,'stronger successes')
    path=root/'sensitivity.csv'
    if path.exists():compare(extra,file('sensitivity'))
    else:write(root,'sensitivity',extra)
if __name__=='__main__':
    for s in sys.argv[1:] or ['F']:check_mode(s)

