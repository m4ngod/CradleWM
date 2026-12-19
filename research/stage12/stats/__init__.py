"""Stage 12 paired analysis. Only the supplied metric rows enter the analysis."""
import csv
from decimal import Decimal
from pathlib import Path
import math

import numpy as np


GROUPS = tuple(range(16))
CONTEXTS = ('A', 'B', 'C')
KINDS = ('transfer', 'simple', 'null')
DEVICES = ('transfer',) * 4 + ('simple', 'null')
PRIMARY = ('closed', 'scratch', 'shuffled', 'random', 'oldop', 'wrongop',
           'simpleop', 'cwm11', 'rule11', 'paired')
POOLS = {'R': ('closed', 'scratch', 'shuffled', 'random', 'cwm11', 'rule11'),
         'P': ('oldop', 'wrongop', 'simpleop'), 'strict': PRIMARY + ('h',)}
METRICS = ('mae', 'hit', 'adopted')
FLAGS = ('R', 'P', 'both', 'strict')
SEED = 120713
N_BOOT = 20_000


def _validate(rows):
    cells = {(g, c, d): {} for g in GROUPS for c in CONTEXTS for d in range(6)}
    arms = {'full', 'h', *PRIMARY}
    for idx, row in enumerate(rows):
        try:
            g, d = float(row['group']), float(row['device'])
            ctx, kind, arm = row['context'], row['kind'], row['arm']
            mae, hit, adopted = (float(row[col]) for col in METRICS)
        except (KeyError, ValueError, TypeError, OverflowError) as e:
            raise ValueError(f'Invalid input row {idx}') from e
        if (g not in GROUPS or d not in range(6) or ctx not in CONTEXTS
                or kind != DEVICES[int(d)]):
            raise ValueError(f'Unknown or inconsistent group/context/device/kind at row {idx}')
        if not isinstance(arm, str) or not arm or arm.strip() != arm:
            raise ValueError(f'Invalid method at row {idx}')
        if not math.isfinite(mae) or mae < 0 or hit not in (0, 1) or adopted not in (0, 1):
            raise ValueError(f'Invalid metric at row {idx}')
        cell = cells[int(g), ctx, int(d)]
        if arm in cell:
            raise ValueError(f'Duplicate arm {arm} at row {idx}')
        arms.add(arm)
        cell[arm] = dict(mae=mae, hit=int(hit), adopted=int(adopted))
    for key, cell in cells.items():
        if arms != set(cell):
            raise ValueError(f'Unbalanced at {key}, missing {sorted(arms - set(cell))}')
    return cells, sorted(arms)


def _avg(values):
    values = list(values)
    return math.fsum(values) / len(values)


def _paired(cells):
    # Preserve both contexts and all four transfer devices in each group.
    def group_scores(arm):
        return np.asarray([_avg(cells[g, c, d][arm]['mae']
                                for c in ('A', 'B') for d in range(4)) for g in GROUPS])

    idx = np.random.default_rng(SEED).integers(0, len(GROUPS), size=(N_BOOT, len(GROUPS)))
    alpha = .05 / (2 * len(PRIMARY))
    left = group_scores('full')
    rows = []
    for i, arm in enumerate(PRIMARY, 1):
        right = group_scores(arm)
        contrast = left - right
        with np.errstate(over='raise', invalid='raise'):
            boot = contrast[idx].mean(axis=1)
            lo, hi = np.quantile(boot, [alpha, 1 - alpha], method='linear')
        rows.append(dict(id=i, left='full', right=arm, n_groups=len(GROUPS), n=128,
                         mae_left=_avg(left), mae_right=_avg(right), diff=_avg(contrast),
                         lo=float(lo), hi=float(hi), win=int(hi < 0.0)))
    return rows


def _flag(key, cell):
    g, context, device = key
    full = cell['full']
    row = dict(group=g, context=context, device=device, kind=DEVICES[device],
               full_mae=full['mae'], adopted=full['adopted'])
    a = Decimal(str(full['mae']))
    for name, pool in POOLS.items():
        best = min(pool, key=lambda k: cell[k]['mae'])
        b = Decimal(str(cell[best]['mae']))
        row[name + '_best'] = best
        row[name + '_mae'] = float(b)
        row[name + '_gain'] = float(b - a)
        row[name] = int(full['adopted'] and b - a >= Decimal('0.05')
                        and a <= Decimal('0.90') * b)
    row['both'] = row['R'] * row['P']
    return row


def analyze(rows, outdir):
    """Check a complete balanced result set and return the four named output tables."""
    cells, arms = _validate(rows)
    flags = {key: _flag(key, cell) for key, cell in cells.items()}
    rates, means = [], []
    for context in ('A', 'B', 'C', 'AB'):
        for kind in KINDS:
            keys = [k for k in cells if k[1] in context and DEVICES[k[2]] == kind]
            group = dict(context=context, kind=kind)
            for arm in arms:
                means.append(dict(**group, arm=arm, n=len(keys),
                                  **{m: _avg(cells[k][arm][m] for k in keys) for m in METRICS}))
            counts = {name: sum(flags[k][name] for k in keys) for name in ('adopted', *FLAGS)}
            rates.append(dict(**group, n=len(keys),
                              **{m + '_count': count for m, count in counts.items()},
                              **{m: count / len(keys) for m, count in counts.items()}))
    tables = dict(primary=_paired(cells), means=means, flags=list(flags.values()), rates=rates)
    folder = Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        with (folder / (name + '.csv')).open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return tables
