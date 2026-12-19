"""Run the 22 offline checks from a CradleWM checkout with Python and NumPy."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CHECKS = {
    "stage11": (
        "verify.py",
        "-m scoring.test_scoring",
        "-m incumbent.test_equivalence",
        "houdini/verify.py",
        "api_test.py",
    ),
    "stage12": (
        "verify.py",
        "replay_example.py",
        "-m stats.test_stats",
        "paired/dev.py",
        "-m baselines.test_baselines",
        "dev.py",
        "next_check.py C D",
        "-m order.check",
        "-m last.check",
        "diagnosis.py",
        "controller_test.py C D",
        "retention.py",
    ),
    "stage13": (
        "test_api.py",
        "inspect13.py",
        "economy.py",
        "-m neural.test",
        "-m physical.audit",
    ),
}


def check_stage(stage):
    """Use one interpreter per check to isolate modules with matching names."""
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    errors = []
    for command in CHECKS[stage]:
        result = subprocess.run(
            [sys.executable, "-B", *command.split()],
            cwd=ROOT / stage, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        )
        if result.returncode:
            errors.append(f"{stage} {command}\n{result.stdout}")
        status = "FAIL" if result.returncode else "PASS"
        print(f"{status}  {stage}  {command}", flush=True)
    return errors


def main():
    with ThreadPoolExecutor(max_workers=len(CHECKS)) as pool:
        failures = [message for batch in pool.map(check_stage, CHECKS)
                    for message in batch]
    for message in failures:
        print(message, file=sys.stderr)
    total = sum(map(len, CHECKS.values()))
    print(f"Passed {total - len(failures)} of {total} offline checks.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
