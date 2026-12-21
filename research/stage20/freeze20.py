from base20 import *
def freeze(which,create=False):
    if which=='model':
        files=[P/n for n in ('PLAN.md','base20.py','freeze20.py','run20.py','score20.py')]
        for d in ['legacy','bench','src']:
            files.extend((P/d).glob('*.py'))
    else:
        files=[P/'model.lock']+[P/'worlds'/('fresh_'+c+'.py') for c in 'efgh']
    m={p.relative_to(P).as_posix():sha(p) for p in sorted(files)}
    f=P/(which+'.lock')
    if create:
        with f.open('x',encoding='utf8') as fp:json.dump(m,fp,sort_keys=True,indent=2)
    assert m==json.loads(f.read_text(encoding='utf8')),which
    return sha(f)
def check():
    if not __debug__:raise ValueError('run with assertions enabled')
    return [freeze(i) for i in ['model','worlds']]
if __name__=='__main__':
    if len(sys.argv)>1:
        name=sys.argv[1];assert name in {'model','worlds'}
        if name=='worlds':freeze('model')
        print(freeze(name,True))
    else:print(check())

