"""Run with python -m stream.run from the package root."""
import csv
import json
from pathlib import Path

import numpy as np

from cradlewm import CradleWM, agent, fit_candidate, decide
from native.latched import new_solve, RANGES

ROOT = Path(__file__).resolve().parent
NPOOL = 16


def draw(rng, k):
    lo, hi = np.array(RANGES[k]).T
    return rng.uniform(lo, hi)[None, :]


def evaluate(k, parameters, paths):
    shape = paths.shape[:-1]
    value = new_solve(k, paths.reshape(1, -1, 41), parameters)
    return value[0, :, -1].reshape(shape) * 1000


def simulate():
    for pool_id, seed in enumerate(np.random.SeedSequence(1460223).spawn(NPOOL)):
        design, *objects = seed.spawn(33)
        rng = np.random.default_rng(design)
        bank = [(agent.prep(rng, 1)[0], agent.pairs(rng, 256),
                 agent.pairs(rng, 4), agent.pairs(rng, 40)) for _ in range(4)]
        for i, stream in enumerate(objects):
            k = 2 + i // 8
            rng = np.random.default_rng(stream)
            params = draw(rng, k)
            new, old, frozen = CradleWM(), CradleWM(), CradleWM()
            for t, (w, v, h, test) in enumerate(bank, 1):
                if t == 4:
                    k = 2 + (k - 1) % 4
                    params = draw(rng, k)
                truth = evaluate(k, params, test)
                target = truth[:, 0] - truth[:, 1]

                def loss(model):
                    return float(np.mean(np.abs(model.predict(test) - target)))

                values = []

                def observe(path):
                    value = evaluate(k, params, path) + rng.normal(0, 0.35)
                    values.append(float(value))
                    return value

                prior_new, prior_old = loss(new), loss(old)
                review = new.update(w, v, h, observe)
                new_switch = bool(review.decision and review.decision.accept)
                old_switch = False
                if review.decision:
                    p, y = map(np.array, (review.candidate, review.observed))
                    old_switch = decide(p, np.zeros_like(p), y).accept
                    if old_switch:
                        labels = np.array(values[8:24]).reshape(8, 2)
                        fit = fit_candidate(v[list(review.selected)], labels[:, 0] - labels[:, 1])
                        np.testing.assert_allclose(fit(h), p, rtol=0, atol=1e-10)
                        old = CradleWM(fit)
                if t == 1:
                    assert new_switch == old_switch
                    frozen = old
                a, b = loss(new), loss(old)
                if t == 1:
                    assert abs(a - b) < 1e-10
                yield dict(pool=pool_id, object=i, encounter=t, law=k, contacts=len(values),
                           new=a, old=b, freeze=loss(frozen), switch_new=int(new_switch),
                           switch_old=int(old_switch), hurt_new=int(new_switch and a > prior_new),
                           hurt_old=int(old_switch and b > prior_old),
                           prior_new=prior_new, prior_old=prior_old)
        print('pool', pool_id + 1, flush=True)


def summarize(rows):
    idx = np.random.default_rng(600434).integers(NPOOL, size=(20000, NPOOL))
    result = {}
    for t in range(1, 5):
        batch = [r for r in rows if r['encounter'] == t]
        assert len(batch) == 32 * NPOOL
        means = {k: float(np.mean([r[k] for r in batch])) for k in ('new','old','freeze','contacts')}
        counts = {k: int(sum(r[k] for r in batch)) for k in ('switch_new','switch_old','hurt_new','hurt_old')}
        effects = {}
        for base in ('old', 'freeze'):
            d = np.array([r['new'] - r[base] for r in batch]).reshape(NPOOL, -1).mean(1)
            effects['vs_' + base] = [float(d.mean()), *np.quantile(d[idx].mean(1), [.025, .975]).tolist()]
        result[t] = {**means, **counts, **effects}
    return result


if __name__ == '__main__':
    rows = list(simulate())
    with (ROOT / 'objects.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / 'summary.json').write_text(json.dumps(summarize(rows), indent=2) + '\n')
