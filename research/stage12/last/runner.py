"""F launch correction. The locked last.study imported run.* after importing
order.study.evaluate. This replaced E's three-argument entry point by A's
two-argument evaluator, so the first invocation stopped before any fits.
Keep the original seals and explicitly reference the E evaluator here.
"""
from last import study as F
from order import study as E
from concurrent.futures import ProcessPoolExecutor,as_completed

def run_one(g):
    F.evaluate=E.evaluate
    return F.work('F',g)
if __name__=='__main__':
    F.check('F')
    assert F.digest([F.D/'sealed.json'])==F.json.loads((F.D/'exam.json').read_text())['prior']
    assert F.digest([F.P/'last/runner.py'])==F.json.loads((F.D/'runner.json').read_text())
    (F.P/'private').mkdir(exist_ok=True)
    assert not list((F.P/'private').glob('F*.json'))
    with ProcessPoolExecutor(max_workers=16) as pool:
        for f in as_completed([pool.submit(run_one,j) for j in range(16)]):print(f.result(),end=' ',flush=True)
    F.summarize('F')
