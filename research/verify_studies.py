"""Check the public study summaries, code and preprint hashes. Run from any directory with NumPy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[1]
TESTS = {
    "research": ["verify_stage30.py"],
    "research/stage14": ["lock14.py", "demo14.py", "serial_gap.py"],
    "research/stage15": ["lock15.py", "demo15.py"],
    "research/stage16": ["freeze.py", "validate_worlds.py"],
    "research/stage17": ["freeze.py", "validate_worlds.py"],
    "research/stage18": ["freeze.py", "validate.py"],
    "research/stage19": ["freeze19.py"],
    "research/stage20": ["freeze20.py", "check_worlds20.py"],
    "research/stage21": ["freeze21.py", "sanity21.py"],
    "research/stage21b": ["lockb.py", "seal2.py final"],
    "research/stage23": ["lock.py study"],
    "research/stage25": ["verify_summary.py", "check.py --smoke"],
    "research/stage24": ["checkworlds.py", "aggregates24.py", "replay24.py --example"],
}


def run(task):
    folder, command = task
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run([sys.executable, "-B", *command.split()],
                          cwd=ROOT / folder, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf8", errors="replace")
    print("FAIL" if proc.returncode else "PASS", folder, command, flush=True)
    if proc.returncode:
        print(proc.stdout, file=sys.stderr)
    return proc.returncode == 0


def check_files():
    manifest = ROOT / "research" / "studies.sha256"
    lines = manifest.read_text("utf8").splitlines()
    for row in lines:
        digest, name = row.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("File differs from the published version " + name)
    print("Verified", len(lines), "file checksums.", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    check_files()
    jobs = [(folder, cmd) for folder, commands in TESTS.items() for cmd in commands]
    with ThreadPoolExecutor(max_workers=4) as pool:
        passed = sum(pool.map(run, jobs))
    print(f"Passed {passed} of {len(jobs)} checks.")
    if passed != len(jobs):
        raise SystemExit(1)
    if "--replay" in sys.argv:
        sys.exit(0 if run(("research/stage24", "replay24.py")) else 1)
