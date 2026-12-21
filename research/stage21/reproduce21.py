"""Rerun in a new child directory without changing the reference data."""
from pathlib import Path
import os,hashlib,shutil,sys,subprocess,json
P=Path(__file__).resolve().parent
def sha(t):return hashlib.sha256(t.read_bytes()).hexdigest()
def main():
    if not __debug__:raise ValueError('Assertions are required')
    workers=int(sys.argv[1]) if len(sys.argv)>1 else 8
    if not 1<=workers<=48:raise ValueError('Choose 1..48 worker processes.')
    sums=P/'SHA256SUMS.txt'
    if sums.exists():
        for s in sums.read_text('utf8').splitlines():
            d,k=s.split('  ',1)
            assert sha(P/k)==d,k
    base=P/'tmp';base.mkdir(exist_ok=True)
    import tempfile
    wd=Path(tempfile.mkdtemp(prefix='run21-',dir=base))
    print('Working directory',wd,flush=True)
    for name in ('src','legacy','worlds','history'):
        shutil.copytree(P/name,wd/name,ignore=shutil.ignore_patterns('__pycache__'))
    for f in P.iterdir():
        if f.suffix in ('.py','.lock') or f.name=='PLAN.md':
            if f.name!='dev21.py':shutil.copyfile(f,wd/f.name)
    (wd/'results').mkdir()
    env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',TEMP=str(wd),TMP=str(wd))
    for task in ('freeze21.py','sanity21.py','history21.py','privileged.py',f'run21.py runs {workers}',
            'score21.py runs results/main',f'familiar21.py familiar {workers} results/familiar.csv',
            'stress21.py','checks21.py','diagnostics21.py','validation21.py','repeat21.py'):
        print(task,flush=True)
        with (wd/'run.log').open('ab') as f:
            subprocess.run([sys.executable,'-B',*task.split()],cwd=wd,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    ref=P/'evidence' if (P/'evidence').is_dir() else P
    for rel in ('runs','familiar'):
        lock=Path(rel)/'forecasts.lock'
        assert sha(wd/lock)==sha(ref/lock),str(lock)
        records=json.loads((wd/lock).read_text('utf8'))
        assert len(records)==192
        for k,v in records.items():
            assert sha(wd/rel/k)==v,k
            if k.endswith('log.jsonl'):assert sha(ref/rel/k)==v,k
    n=0
    for f in (P/'results').rglob('*'):
        if f.is_file():
            rel=f.relative_to(P)
            assert sha(f)==sha(wd/rel),rel
            n+=1
    print('Reproduced both forecast manifests, 384 observation, log and prediction files, and',n,'result files byte for byte.')
if __name__=='__main__':main()
