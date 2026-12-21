from base21 import *
CODES='abcd'
def lock(label='design',seal=False):
    if not __debug__:raise RuntimeError('Assertions required')
    if label=='design':
        paths=[P/n for n in ('PLAN.md','lock.py','base21.py','agentb.py','refit_agent.py','learner.py','intervene.py')]
        paths+=[p for d in ('src','code','legacy') for p in (P/d).glob('*.py')]
    else:
        assert label=='study';lock()
        paths=[P/n for n in ('design.lock','run.py','score.py')]+[P/'worlds'/('panel_'+c+'.py') for c in CODES]
    m={f.relative_to(P).as_posix():sha(f) for f in sorted(paths)}
    dest=P/(label+'.lock')
    if seal:
        with dest.open('x',encoding='utf8') as f:f.write(dump(m))
    assert m==json.loads(dest.read_text('utf8')),label
    return sha(dest)
if __name__=='__main__':print(lock(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='seal'))
