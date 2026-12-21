"""Reconstruct the experimental choice from simulation. No stored fits or scores are needed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import run24 as run
import numpy as np

POLICIES = ('active', 'random', 'cover')
METRICS = ('signal', 'mae', 'write_rate')
REFERENCE = Path(__file__).resolve().parent / 'results' / 'conditional.csv'


def fit(job):
    family, index, repeat = job
    seed = [ord(family), index, repeat]
    source, destination, _ = run.env(family, index)
    u, y = run.paid(source, seed, 0)
    _, records, log, _, _ = run.measure(seed, (u, y), source)
    p, q = [run.g.fit(log[key], u, y) for key in ('prior_spec', 'challenger')]
    return seed, source, destination, u, p, q, records, log


def example():
    seed, source, _, _, p, q, _, log = fit(('c', 7, 1))
    pool = run.rng(seed, 2).uniform(-1, 1, (64, 2, 8, 2))
    pool[:, 1, -3:] = pool[:, 0, -3:]
    x = pool[log['policy']['active']['index']]
    noisy = source(x)[0] + run.rng(seed, 3).normal(0, .06, (2, 8, 5))
    for label, array in zip(('Initial', 'Rival', 'Measured'), (p.rollout(x), q.rollout(x), noisy)):
        print(label, 'terminal gap', round(np.linalg.norm(array[0, -1]-array[1, -1]), 3))
    print('Write decision', run.g.validate(p, q, x, noisy)['write'])


def simulate(job):
    seed, f, dest, u, p, q, records, log = fit(job)
    v, z = run.paid(dest, seed, 1)
    models, _ = run.future(seed, 1, v, z, records)
    x = run.test(seed, 1, 8)
    truth = dest(x)[0][:, -1]
    error = {k: np.mean(np.abs(models[k].rollout(x)[:, -1] - truth))
             for k in (*POLICIES, 'before', 'blind')}
    for name in POLICIES:
        selected = 'blind' if log['policy'][name]['write'] else 'before'
        assert records[name] == records[selected]
        np.testing.assert_allclose(error[name], error[selected], atol=1e-12, rtol=0)
    values = []
    for b in range(128):
        rng = np.random.default_rng([241219, *seed, b])
        pool = rng.uniform(-1, 1, (64, 2, 8, 2))
        pool[:, 1, -3:] = pool[:, 0, -3:]
        noise = rng.normal(0, .06, (2, 8, 5))
        choice = run.g.select(p, q, pool, u)
        row = []
        for name in POLICIES:
            x = pool[choice[name]]
            clean = f(x)[0]
            write = run.g.validate(p, q, x, clean + noise)['write']
            row.append((np.linalg.norm(clean[0,-3:]-clean[1,-3:]),
                        error['blind' if write else 'before'], float(write)))
        values.append(row)
    return np.mean(values, axis=0)


def summarize(data):
    # Pool repetitions inside each fit, then acquisitions inside each setting.
    means = np.asarray(data).reshape(24, 3, 3, 3).mean(axis=1)
    draws = np.random.default_rng(241220).integers(0, 8, (30000, 3, 8))
    draws += np.arange(3)[None, :, None] * 8
    with REFERENCE.open(encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    for index, policy in enumerate(POLICIES):
        ref = next(row for row in rows if row['policy'] == policy)
        estimate = means[:, index].mean(axis=0)
        np.testing.assert_allclose(estimate, [float(ref[key]) for key in METRICS], atol=1e-8, rtol=1e-7)
        print(policy, dict(zip(METRICS, estimate.tolist())))
    for metric, name in enumerate(METRICS[:2]):
        for alternative in (1, 2):
            diff = means[:, 0, metric] - means[:, alternative, metric]
            interval = np.quantile(diff[draws].mean((1, 2)), [.025/4, 1-.025/4])
            print(name, 'active minus', POLICIES[alternative], diff.mean(), interval)
    print("Matched the aggregate results for 72 fits and 9,216 conditional choices.")


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Keep assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--example', action='store_true')
    args = parser.parse_args()
    run.check()
    if args.example:
        example()
    else:
        jobs = [(c, i, j) for c in 'abc' for i in range(8) for j in range(3)]
        with ProcessPoolExecutor(args.workers) as pool:
            summarize(list(pool.map(simulate, jobs)))
