"""One-command isolated rerun with aggregate comparison."""
from pathlib import Path
import sys,os,subprocess,shutil,json,hashlib,csv,math
P=Path(__file__).resolve().parent
folders=['','bridge','challenge','rotation','temporal','regression','regression/remix','previous','previous/core8','previous/out','out']
def files():
    return sorted([f.relative_to(P).as_posix() for d in folders for f in (P/d).glob('*') if f.is_file()
                   and f.suffix in ('.py','.md','.json','.csv') and f.name!='SHA256.json'])
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    manifest=json.loads((P/'SHA256.json').read_text())
    for name,value in manifest.items():
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==value,name
    print('Verified',len(manifest),'files.')
def stage(name):
    assert name.replace('_','').isalnum()
    d=P/name
    d.mkdir()
    for sub in ('tmp','private','out','temporal/private','regression/private'):
        (d/sub).mkdir(parents=True)
    for rel in files():
        if rel.endswith('.csv') and rel!='regression/prior.csv':continue
        (d/rel).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(P/rel,d/rel)
    return d
def compare(d):
    paths=[s for s in files() if s.endswith('.csv') and s!='regression/prior.csv']
    exact=0
    for name in paths:
        a,b=P/name,d/name
        if a.read_bytes()==b.read_bytes():exact+=1;continue
        def rows(f):
            with f.open(encoding='utf8',newline='') as h:return list(csv.reader(h))
        x,y=rows(a),rows(b)
        assert len(x)==len(y),name
        for i,(s,t) in enumerate(zip(x,y)):
            assert len(s)==len(t),(name,i)
            for l,r in zip(s,t):
                if l==r:continue
                try:ok=math.isclose(float(l),float(r),rel_tol=1.e-6,abs_tol=1.e-7)
                except ValueError:ok=False
                assert ok,(name,i,l,r)
    print(len(paths),'tables passed,',exact,'byte-identical.')
def execute(d):
    env=dict(os.environ,TEMP=str(d/'tmp'),TMP=str(d/'tmp'),TMPDIR=str(d/'tmp'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    for cmd in ['study.py 10','tables.py','allocation.py run','regression/run.py run','temporal/run.py run','frontier.py run','control.py run']:
        print('Running',cmd,flush=True)
        subprocess.run([sys.executable,'-B']+cmd.split(),cwd=d,env=env,check=True)
if __name__=='__main__':
    verify()
    if len(sys.argv)>1 and sys.argv[1]=='check':sys.exit()
    d=stage(sys.argv[1] if len(sys.argv)>1 else 'replication')
    execute(d);compare(d)
