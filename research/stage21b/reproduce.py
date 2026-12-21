"""Verify and reproduce in a fresh subdirectory. No reference inputs are overwritten."""
from pathlib import Path
import os,hashlib,shutil,sys,subprocess,tempfile,json
P=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def go():
    if not __debug__:raise ValueError('Turn on assertions')
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    n=int(sys.argv[2]) if len(sys.argv)>2 else 12
    assert mode in ('all','first','second') and 1<=n<=48
    sums=P/'SHA256SUMS.txt'
    if sums.exists():
        for row in sums.read_text('utf8').splitlines():
            h,k=row.split('  ',1)
            assert digest(P/k)==h,k
    tmp=P/'tmp';tmp.mkdir(exist_ok=True)
    wd=Path(tempfile.mkdtemp(prefix='rerun-',dir=tmp))
    print('Work directory',wd,flush=True)
    for d in ['src','legacy','code','worlds']:
        shutil.copytree(P/d,wd/d,ignore=shutil.ignore_patterns('__pycache__'))
    for f in P.iterdir():
        if f.is_file() and f.suffix in ('.py','.lock','.md'):shutil.copyfile(f,wd/f.name)
    cmds=['seal2.py final'];cohorts=[]
    if mode in ('all','first'):
        cmds.extend([f'generate.py primary {n}',f'gradeb.py primary results/prospective {n}',
                     f'positive.py positives results/positive {n}','refit.py','auditb.py'])
        cohorts.extend(['primary','positives'])
    if mode in ('all','second'):
        cmds.append(f'second.py fullruns results/full {n}')
        cmds.extend([f'short.py short_runs {n}', f'replication.py replication_runs {n}'])
        cohorts.extend(['fullruns','short_runs','replication_runs'])
    env=dict(os.environ,TEMP=str(wd),TMP=str(wd),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    for cmd in cmds:
        print(cmd,flush=True)
        with (wd/'run.log').open('ab') as f:
            subprocess.run([sys.executable,'-B',*cmd.split()],cwd=wd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    ref=P/'evidence' if (P/'evidence').exists() else P
    for label in cohorts:
        folder=wd/label
        assert digest(folder/'forecasts.lock')==digest(ref/label/'forecasts.lock'),label
        table=json.loads((folder/'forecasts.lock').read_text('utf8'))
        for k,v in table.items():
            assert digest(folder/k)==v,k
            if k.endswith('log.jsonl'):assert digest(ref/label/k)==v,k
        print(label,len(table),'identical forecasts, measurements and logs',flush=True)
    files=[f for f in (wd/'results').rglob('*') if f.is_file()]
    assert len(files)=={'first':11,'second':10,'all':21}[mode]
    for f in files:
        assert digest(f)==digest(P/f.relative_to(wd)),str(f)
    print(len(files),'identical result files')
if __name__=='__main__':go()
