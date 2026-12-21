from pathlib import Path
import hashlib,json,sys
P=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def freeze(base,paths,lock,write):
    manifest={f.relative_to(base).as_posix():sha(f) for f in sorted(paths)}
    if write:
        with lock.open('x',encoding='utf8',newline='\n') as f:f.write(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    if json.loads(lock.read_text())!=manifest: raise RuntimeError('Changed: '+lock.name)
    return sha(lock)
def verify(worlds=True,save=''):
    if not __debug__:raise RuntimeError('assertions required')
    files=[P/n for n in ('PLAN.md','protocol19.py','run19.py','freeze19.py')]
    files+=sorted(f for d in ('prior','history','src') for f in (P/d).glob('*') if f.is_file())
    a=freeze(P,files,P/'learner.lock',save=='learner')
    if not worlds:return a
    paths=[P/'learner.lock']+[P/'worlds'/('panel_'+c+'.py') for c in 'abcd']
    return a,freeze(P,paths,P/'worlds.lock',save=='worlds')
if __name__=='__main__':
    arg=sys.argv[1] if len(sys.argv)>1 else ''
    print(verify(arg=='worlds' or (P/'worlds.lock').exists(),arg))

