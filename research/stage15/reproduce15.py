"""Run the main studies in an empty local directory and compare the raw outputs."""
import os
import sys
from pathlib import Path
import subprocess
import tempfile
from hashlib import sha256

P=Path(__file__).resolve().parent

if __name__=="__main__":
    workers=int(sys.argv[1]) if len(sys.argv)>1 else 5
    assert __debug__ and workers>0
    with tempfile.TemporaryDirectory(prefix="rerun-",dir=P) as out:
        root=Path(out)
        def call(*args):
            subprocess.run([sys.executable,"-B",*map(str,args)],cwd=P,check=True)
        for k in ("a","b"):
            call("run15.py",k,root/k,workers)
        call("analyse15.py",root)
        for k in ("c","d","e"):
            call("follow15.py",k,root/k,workers)
        call("mixed15.py",root/"f",workers)
        for k in ("g","replay"):
            call("hidden15.py",k,root/k,workers)
        call("joint15.py",root/"h",workers)
        def hashes(folder):
            return {p.relative_to(folder):sha256(p.read_bytes()).hexdigest()
                    for p in folder.rglob("*") if p.is_file()}
        old=hashes(P/"results")
        new=hashes(root)
        diff=[str(k) for k in set(old)|set(new) if old.get(k)!=new.get(k)]
        if diff:
            raise RuntimeError("Differences: "+str(diff))
        print("PASS",len(old),"files identical")

