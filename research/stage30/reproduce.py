"""Execute in a fresh extraction with Python and NumPy. No downloads."""
from pathlib import Path
import sys,csv,json,hashlib,math,os,subprocess
p=Path(__file__).resolve().parent
os.chdir(p)
assert __debug__, 'Do not use python -O'
for line in Path('SHA256SUMS').read_text().splitlines():
    h,name=line.split('  ',1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
assert not Path('runs').exists(),'Use a fresh extraction'
def run(*args):
    subprocess.run([sys.executable,'-B',*args],check=True)
def same(x,y):
    if x==y:return True
    try:return math.isclose(float(x),float(y),abs_tol=1.e-9,rel_tol=1.e-9)
    except ValueError:return False
for group in ['dev','main']:
    run('contracts.py',group)
    run('run30.py','all',group,str(int(sys.argv[1]) if len(sys.argv)>1 else 6))
    base=Path('runs')/group
    run('trace30.py',str(base))
    run('functions30.py',str(base))
    for expected in sorted((Path('expected')/group).iterdir()):
        got=base/'stats'/expected.name
        if expected.suffix=='.json':
            assert json.loads(expected.read_text())==json.loads(got.read_text()),expected
        else:
            with expected.open(newline='') as a,got.open(newline='') as b:
                for i,(x,y) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
                    assert all(same(u,v) for u,v in zip(x,y,strict=True)),(expected,i,x,y)
        print('Checked',expected,flush=True)
print('All tables and audits passed.')
