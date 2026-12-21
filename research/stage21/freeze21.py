from base21 import *
def mapping(label):
    if label=='learner':
        fs=[P/f for f in ('PLAN.md','base21.py','freeze21.py')]+[f for z in ['src','legacy'] for f in (P/z).glob('*.py')]
    else:
        fs=[P/f for f in ('learner.lock','run21.py','score21.py','history21.py')]+[P/'worlds'/('panel_'+c+'.py') for c in 'efgh']
    return {f.relative_to(P).as_posix():sha(f) for f in sorted(fs)}
def verify(label='worlds',write=False):
    if not __debug__:raise RuntimeError('Use assertions')
    if label=='worlds':verify('learner')
    p=P/(label+'.lock')
    m=mapping(label)
    if write:
        with p.open('x',encoding='utf8') as f:f.write(dump(m))
    assert json.loads(p.read_text('utf8'))==m,label
    return sha(p)
if __name__=='__main__':
    print(verify(sys.argv[1] if len(sys.argv)>1 else 'worlds',len(sys.argv)>2 and sys.argv[2]=='lock'))
