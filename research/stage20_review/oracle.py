"""Retrospective limits of the frozen Stage 20 bridge on fixed test commands.

These fits deliberately see all 512 clean outcomes per device. They diagnose
representational limits of stored factors, never select an online predictor.
The original source pair and all physically correct source pairs are separate
diagnostics. The optional five intercepts relax the fixed reset convention.
Run python -B oracle.py with the original stage20 folder beside this folder.
"""
from attribution import *
from align20 import phi, extract
from learner20 import interface
from itertools import permutations


def bounds(B, y):
    """Numerical lower and upper bounds on min_theta ||y - B theta||_1/n.

    Minimize a smooth approximation using damped Newton steps in a QR basis.
    The reported upper bound always uses the actual absolute residual.
    A dual vector u with infinity norm <= 1 and B.T u = 0 gives y.T u/n
    as a lower bound. For finite projection error, subtract a Cauchy bound
    using ||theta*||_2 <= (||y||_2 + n * upper) / sigma_min(B).
    """
    n, p = B.shape
    assert n == len(y) == 512 * 5 and p in (4, 9)
    sigma = np.linalg.svd(B, compute_uv=False)[-1]
    assert sigma > 1e-9
    Q, R = np.linalg.qr(B, mode="reduced")
    a = Q.T @ y
    for delta in (.1, .03, .01, .003, .001, .0003, .0001, .00003):
        for _ in range(50):
            r = y - Q @ a
            v = np.sqrt(r*r + delta**2)
            g = Q.T @ (r/v)
            if np.linalg.norm(g) < 1e-8:
                break
            H = Q.T @ ((delta**2/v**3)[:, None] * Q)
            step = np.linalg.solve(H, g)
            change = Q @ step
            scale = 1.
            while scale > 1e-10 and np.hypot(r - scale * change, delta).sum() > v.sum() - .01 * scale * (g @ step):
                scale *= .5
            a += scale * step

    residual = y - B @ np.linalg.solve(R, a)
    upper = np.mean(np.abs(residual))
    r = y - Q @ a
    u = r / np.hypot(r, delta)
    u -= Q @ (Q.T @ u)
    u /= max(1., np.abs(u).max())
    assert np.max(np.abs(u)) <= 1.
    feasibility = np.linalg.norm(B.T @ u)
    penalty = feasibility * (np.linalg.norm(y)/n + upper) / sigma
    lower = np.mean(y*u) - penalty
    assert feasibility < 1e-9 and 0. <= upper - lower < 1e-6
    return dict(lb=lower, ub=upper, gap=upper-lower, dual_residual=feasibility,
                residual_correction=penalty, sigma_min=sigma)


def replay(row):
    condition, stream = row['condition'], row['stream']
    c, g, k = stream[0], int(stream[1:]), int(row['visit'])
    schedule = curriculum(c, g)
    role, device = schedule[k]
    assert role == row['role'] and role in ('ab', 'cd')
    folder = ROOT / 'evidence' / condition / stream
    with np.load(folder / 'obs.npz', allow_pickle=False) as z:
        bank = {name: extract(i, *[z[str(i)+j] for j in 'uyr'], None)
                for i, (name, _) in enumerate(schedule[:k])}
        resets, u, obs = [z[str(k)+j] for j in 'ruy']
    assert len(u) == 3
    zero = resets.mean(axis=0)
    seed = {'three': 0, 'replica': 1}[condition]
    test = probes(c, g, k, seed, 8)
    truth = device(test)
    centered = (truth - zero).ravel()
    features = phi(test)[:, ::-1]
    bias = np.tile(np.eye(5), (len(test), 1))
    combos = [(i, j) for i, j in permutations(bank, 2)
              if identity(i, g)[0] == role[0] and identity(j, g)[1] == role[1]]
    original = tuple(role)
    assert original in combos
    out = {key: row[key] for key in ('condition', 'panel', 'stream', 'visit', 'role',
           'method', 'origins', 'correct', 'strict', 'single8', 'cwm8', 'ideal8',
           'receiver8', 'linked8', 'rewire8')}
    out.update(n_pairs=len(combos), pairs='|'.join(i+','+j for i, j in combos),
               reset_norm=np.linalg.norm(zero),
               reset_mean_abs_error=np.mean(np.abs(zero-device(np.empty((1,0,2)))[0])))
    single = float(row['single8'])
    ideal = float(row['ideal8'])
    designs = {}
    for i, j in combos:
        F, H = bank[j].f, bank[i].h
        B = np.einsum('nja,bjc->ncab', features @ F, H[:, :8]).reshape(-1, 4)
        designs[i, j] = B
        if (i, j) == original:
            # Reconstruct the original paid-data fit before oracle optimization.
            folds = [(np.arange(3) != f, np.arange(3) == f) for f in range(3)]
            model, _ = interface(lag(phi(u), 8).reshape(-1, 8, 9),
                                 obs - zero, zero, F, H, folds)
            prediction = model.rollout(test)[:, -1]
            check_pred = (B @ model.link.ravel()).reshape(-1, 5) + zero
            assert np.max(np.abs(prediction - check_pred)) < 1e-10
            out['reconstructed_ideal8'] = mae(prediction, truth)
            out['ideal8_discrepancy'] = abs(out['reconstructed_ideal8'] - ideal)
            assert out['ideal8_discrepancy'] < 1e-11

    for suffix in ('', '_bias'):
        results = {pair: bounds(np.column_stack([B, bias]) if suffix else B, centered)
                   for pair, B in designs.items()}
        out.update({k+suffix: v for k, v in results[original].items()})
        # Minimize lower and upper endpoints separately over eligible pairs.
        low = min(v['lb'] for v in results.values())
        high = min(v['ub'] for v in results.values())
        out['all_lb'+suffix] = low
        out['all_ub'+suffix] = high
        out['all_gap'+suffix] = high - low
        out['max_gap'+suffix] = max(v['gap'] for v in results.values())
        out['max_dual_residual'+suffix] = max(v['dual_residual'] for v in results.values())
        out['max_residual_correction'+suffix] = max(v['residual_correction'] for v in results.values())
        for prefix in ('', 'all_'):
            lb, ub = out[prefix+'lb'+suffix], out[prefix+'ub'+suffix]
            assert lb <= ub and ub <= ideal + 1e-9
            # No row is close enough to the comparison threshold to be ambiguous.
            assert lb > single + 1e-8 or ub < single - 1e-8
            out[prefix+'cannot_beat_single'+suffix] = int(lb > single)
    for prefix in ('', 'all_'):
        assert out[prefix+'ub_bias'] <= out[prefix+'ub'] + 1e-6
    return out


def audit(dest):
    check()
    scores = read(ROOT / 'results' / 'main' / 'scores.csv')
    rows = [replay(v) for v in scores if v['mix'] == '1' and v['condition'] in ('three', 'replica')]
    assert len(rows) == len({(v['condition'], v['stream'], v['role']) for v in rows}) == 128
    flags = ('cannot_beat_single', 'cannot_beat_single_bias',
             'all_cannot_beat_single', 'all_cannot_beat_single_bias')
    metrics = ('single8', 'ideal8', 'lb', 'lb_bias', 'all_lb', 'all_lb_bias')
    print('condition panel n pairs', *metrics, *flags)
    for panel in ('e', 'f', 'g', 'h', 'fgh', 'efgh'):
        both = [v for v in rows if v['panel'] in panel]
        for cond in ('three', 'replica'):
            part = [v for v in both if v['condition'] == cond]
            assert len(part) == len(panel) * 16
            print(cond, panel, len(part), sum(v['n_pairs'] for v in part),
                  *(f"{mean(float(v[k]) for v in part):.7f}" for k in metrics),
                  *(sum(v[k] for v in part) for k in flags))
        print('same target in both', panel,
              *(len(set.intersection(*[{(v['stream'], v['role']) for v in both
                                        if v['condition'] == cond and v[k]}
                                       for cond in ('three', 'replica')])) for k in flags))
    for k in ('ideal8_discrepancy', 'max_gap', 'max_gap_bias',
              'max_dual_residual', 'max_dual_residual_bias',
              'max_residual_correction', 'max_residual_correction_bias'):
        print(k, max(v[k] for v in rows))
    check()
    write(dest / 'oracle.csv', rows)


if __name__ == '__main__':
    audit(D / 'results')
