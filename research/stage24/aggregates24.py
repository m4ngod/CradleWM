"""Verify the Stage 24 comparisons from public summaries without any individual scores."""
from pathlib import Path
import csv
from statistics import mean
import math
import run24

P = Path(__file__).resolve().parent


def rows(name):
    with (P/'results'/name).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-9), (a, b)


def main():
    if not __debug__:
        raise ValueError("Run without optimization")
    run24.check()
    run24.verify('analysis')
    groups = {(r['families'], r['role']): r for r in rows('summary.csv')}
    assert len(groups) == 20
    for (panel, role), row in groups.items():
        assert int(row['n']) == len(panel)*24
        if len(panel) == 1:
            continue
        for name in ('active8', 'before8', 'jepa8', 'comet8', 'sysid8', 'active32'):
            close(row[name], mean(float(groups[c, role][name]) for c in panel))
    assert int(groups['c','S']['recover']) == 24
    assert int(groups['abc','R']['loop']) == 25
    assert int(groups['abc','R']['strict']) == 22
    refs = rows('primary.csv')
    assert len(refs) == 8
    for r in refs:
        def error(method, panel='abc'):
            return mean(float(groups[panel, role][method+'8']) for role in r['roles'])
        model, ref = error('active'), error(r['vs'])
        close(r['active'], model)
        close(r['ref'], ref)
        close(r['delta'], model-ref)
        close(r['improvement'], 1-model/ref)
        for c in 'abc':
            close(r[c], error('active',c) - error(r['vs'],c))
        assert float(r['low']) < float(r['high'])
        all_families = all(float(r[c]) <= 0 for c in 'abc')
        assert int(r['passed']) == int(float(r['high']) < 0 and (r['roles'] != 'SRD' or all_families))
        print(r['roles'], r['vs'], f"{100*(1-model/ref):.2f}%")
    policies = {row['policy']: row for row in rows('conditional.csv')}
    for name in ('random', 'cover'):
        improvement = 1 - float(policies['active']['mae'])/float(policies[name]['mae'])
        print('Conditional replay vs', name, f"{100*improvement:.2f}%")
    print('Verified summary arithmetic for eight planned comparisons and three replay policies.')


if __name__ == '__main__':
    main()
