"""Replay the sequence in last/PLAN.md. The fourth item is always reserved."""
from next_check import readroot,write,compare
from run import *
import language12 as current
from order import study
from last import study as final

def replay(mode,deep=False):
    root=P/'results'/mode
    src=json.loads((root/'operators.json').read_text('utf8'))
    key=lambda r:(int(r['group']),r['context'],int(r['device']))
    policy={key(r):r for r in readroot(root,'policy')}
    flags={key(r):r for r in readroot(root,'flags')}
    output=[];verify_count=0
    for g,state in enumerate(src):
        assert state['group']==g
        ops=[lex.Primitive(q) for q in state['devices']]
        book=current.RuleBook()
        live=deep and g in (0,7) and mode in ['E','F']
        if live:env=(study if mode=='E' else final).new_devices(g,mode)
        for c,context in enumerate('ABC',1):
            body=state['rules'][c-1]
            rule=current.load(body['full'])
            evidence=[(ops[8+i].id,bool(int(policy[g,context,i]['kept']))) for i in range(3)]
            idx=book.admit(rule,evidence)
            book=current.RuleBook(json.loads(encode(book.export())))
            if idx:assert idx==lex.fingerprint(book.get(idx).export())
            if live:
                def packet(j):
                    fn=env[j][c]
                    x,e,y=data(fn,g+(48 if mode=='E' else 64),j,c)
                    return ops[j],x[:48],y,x[48:64],fn(x[48:64])+e[48:]
                learned,shuff,trace=current.learn_pair([packet(j)[:3] for j in range(8)])
                assert lex.fingerprint(learned.export())==lex.fingerprint(body['full'])
                assert lex.fingerprint(shuff.export())==lex.fingerprint(body['shuffled'])
                assert current.RuleBook().validate(learned,shuff,[packet(i) for i in range(8,11)])==idx
                f=current.prepare(book.get(idx) if idx else learned,shuff,*packet(11)[:4])
                pred,ok,_=f(packet(11)[4])
                assert ok==bool(int(policy[g,context,3]['kept']))
                x=design(g+(48 if mode=='E' else 64),11,c)[0][64:]
                assert abs(mae(pred(x),env[11][c](x))-float(policy[g,context,3]['heldout']))<1e-9
                try:f(packet(11)[4])
                except RuntimeError:pass
                else:raise AssertionError('Repeated review')
                verify_count+=4
            # Open test statistics only after the admission decision.
            fourth=policy[g,context,3]
            outcome=flags[g,context,3]
            saved=int(bool(idx))
            output.append(dict(group=g,context=context,votes=sum(v for _,v in evidence),saved=saved,
                        address=idx or '',fourth_R=saved*int(outcome['R']),fourth_strict=saved*int(outcome['strict']),
                        reused=saved*int(fourth['kept']),reused_R=saved*int(fourth['counts_as_R']),
                        reused_strict=saved*int(fourth['counts_as_strict'])))
    if (root/'retention.csv').exists():compare(output,readroot(root,'retention'))
    else:write(root,'retention',output)
    for c in ['A','B','AB','C']:
        print(mode,c,'saved, R, strict, reuse, reuse R, reuse strict',
              *[sum(r[k] for r in output if r['context'] in c) for k in ('saved','fourth_R','fourth_strict','reused','reused_R','reused_strict')])
    if deep:print(mode,verify_count,'recomputed choices')
if __name__=='__main__':
    for name in sys.argv[1:] or ('C','D','E','F'):replay(name,True)

