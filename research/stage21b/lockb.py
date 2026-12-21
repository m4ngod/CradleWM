from base21 import *
def freeze(part='protocol',create=False):
    if not __debug__:raise RuntimeError('Assertions required')
    if part=='agent':
        paths=[P/k for k in ('PLAN.md','base21.py','agentb.py','lockb.py','code/statebank.py')]
        paths += [p for d in ('src','legacy') for p in (P/d).glob('*.py')]
    else:
        assert part=='protocol'
        freeze('agent')
        paths=[P/k for k in ('agent.lock','generate.py','evaluate.py')]+[P/'worlds'/('panel_'+c+'.py') for c in 'ijkl']
    m={f.relative_to(P).as_posix():sha(f) for f in sorted(paths)}
    dest=P/(part+'.lock')
    if create:
        with dest.open('x',encoding='utf8',newline='\n') as f:f.write(dump(m))
    assert m==json.loads(dest.read_text('utf8')),part
    return sha(dest)
if __name__=='__main__':print(freeze(sys.argv[1] if len(sys.argv)>1 else 'protocol',len(sys.argv)>2 and sys.argv[2]=='seal'))
