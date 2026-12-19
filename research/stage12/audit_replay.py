"""Additional checks of unseen predictions, gate decisions and old-vs-new numerical bodies."""
from run import *
from verify import read
import cradle12
def examine():
    from exam import make
    lookup={(int(v['group']),int(v['device']),v['context'],v['arm']):v for v in read('scores')}
    n=0;review=0;rules=0
    for g in range(16):
        contents=json.loads((P/'private'/f'group{g:02d}.json').read_text('utf8'))
        env=make(g);registry=lex.Language()
        for i,entry in enumerate(contents['devices']):
            source=env[i][0];x,e,y=data(source,g,i,0)
            op=lex.Primitive(entry)
            record=contents['source'][i]
            assert abs(mae(source(x[64:]),op.apply(x[64:]))-record['chosen'])<1.e-10
            if record['installed']:
                assert record['validation_old']-record['validation_new']>.05
                assert record['validation_new']<.9*record['validation_old']
                registry.add(op)
            assert registry.check()==contents['history'][i]['state']
        # Recompute each decision, even if no new offer was accepted.
        for log in contents['logs']:
            j=log['device'];k='ABC'.index(log['context']);i=j+8
            op=lex.Primitive(contents['devices'][i])
            prog=rw.Rewrite(**contents['rules'][k]['full'])
            sensor=env[i][k+1]
            x,e,y=data(sensor,g,i,k+1);rx=x[48:64];tx=x[64:]
            ry=sensor(rx)+e[48:];truth=sensor(tx)
            assert np.allclose(ry,log['ry'],atol=1e-10,rtol=0)
            b=np.array(log['base'])
            for arm,v in log['review'].items():
                assert incumbent.duel(np.array(v),b,ry)==log['decision'][arm]
                review+=1
            def ref(arm):return lookup[g,j,log['context'],arm]
            main=prog.calibrate(op,x[:48],y)
            assert np.allclose(main(rx),log['review']['full'],rtol=0,atol=1e-10)
            def compare(pred,arm):
                assert abs(mae(pred,truth)-float(ref(arm)['mae']))<1.e-9
            compare(prog.run(op,tx),'raw_uncalibrated')
            compare(main(tx),'raw_full')
            if log['decision']['full']:compare(main(tx),'full')
            else:assert ref('full')['prediction']==ref('old')['prediction']
            if j==g%4 and k==g%2:
                previous=incumbent.fit(x[:48],y)
                accept=cradle12.prepare(prog,op,x[:48],y,rx,previous.full)
                deployed,key=accept(ry)
                assert (key=='edit')==log['decision']['full']
                compare(deployed(tx),'full')
                rules+=1
            n+=1
    print('Verified target replays:',n,'review decisions:',review,'independent API reproductions:',rules)
if __name__=='__main__':examine()
