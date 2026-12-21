"""Verify reference evidence and reproduce the measurements without touching them."""
from pathlib import Path
import os,hashlib,shutil,sys,subprocess,tempfile,json
P=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def go():
    if not __debug__:raise ValueError('Enable Python assertions')
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    n=int(sys.argv[2]) if len(sys.argv)>2 else 12
    assert mode in ('all','core','extension') and 1<=n<=48
    sums=P/'SHA256SUMS.txt'
    if sums.exists():
        for row in sums.read_text('utf8').splitlines():
            h,k=row.split('  ',1)
            assert digest(P/k)==h,k
    tmp=P/'tmp';tmp.mkdir(exist_ok=True)
    wd=Path(tempfile.mkdtemp(prefix='rerun-',dir=tmp))
    print('Work directory',wd,flush=True)
    for d in ['src','legacy','code','worlds','archive']:
        shutil.copytree(P/d,wd/d,ignore=shutil.ignore_patterns('__pycache__'))
    for f in P.iterdir():
        if f.is_file() and f.suffix in ('.py','.lock','.md'):shutil.copyfile(f,wd/f.name)
    (wd/'results').mkdir()
    cmds=['lock.py study']
    if mode!='extension':
        cmds.extend([f'run.py runs {n}',f'score.py runs results/main {n}',f'followup.py reruns {n}',
                     'diagnose.py','case23.py','sensitivity.py'])
    if mode!='core':
        cmds.extend([f'extension.py newruns {n}', 'privileged.py'])
    env=dict(os.environ,TEMP=str(wd),TMP=str(wd),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    for cmd in cmds:
        print(cmd,flush=True)
        with (wd/'run.log').open('ab') as f:
            subprocess.run([sys.executable,'-B',*cmd.split()],cwd=wd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    if mode!='extension':
        ref=P/'evidence' if (P/'evidence').is_dir() else P/'runs'
        folder=wd/'runs'
        assert digest(folder/'forecasts.lock')==digest(ref/'forecasts.lock')
        table=json.loads((folder/'forecasts.lock').read_text('utf8'))
        assert len(table)==480
        for k,v in table.items():
            assert digest(folder/k)==v,k
            if k.endswith(('.jsonl','.json')):assert digest(ref/k)==v,k
        print('Verified 480 matching forecasts, measurements and logs')
        for line in (wd/'results/followup/decisions.jsonl').read_text('utf8').splitlines():
            r=json.loads(line)
            assert digest(wd/'reruns'/(r['stream']+'_'+str(r['rep'])+'.npz'))==r['forecasts']
    files=[f for f in (wd/'results').rglob('*') if f.is_file()]
    for f in files:
        assert digest(f)==digest(P/f.relative_to(wd)),str(f)
    reference=[f for f in (P/'results').rglob('*') if f.is_file() and (mode=='all' or (mode=='extension')==('extension' in f.relative_to(P/'results').parts))]
    assert len(files)==len(reference),(len(files),len(reference))
    print(len(files),'identical result files')
if __name__=='__main__':go()
