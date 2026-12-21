"""Verify acquisition, choices, and memory on saved evidence without training.

Default: python -B check19.py
Rebuilt run: python -B check19.py --root history_runs --kind history
Forecasts are optional. Their hashes are checked when present. This is a
log-consistency check, not a check that all the fitted risks are correct.
"""
import argparse
from types import SimpleNamespace
from run19 import *
from freeze19 import sha


def files(root, kind):
    required = {'obs.npz', 'log.jsonl', 'memory.jsonl', 'pred.npz'}
    names = {f'{pol}/{c}{g}/{s}' for _, pol, c, g in jobs(root, kind) for s in required}
    lock = root/'forecasts.lock'
    if not lock.exists():
        lock = P/'evidence'/kind/'forecasts.lock'
    hashes = json.loads(lock.read_text()) if lock.exists() else None
    if hashes is not None:
        assert set(hashes) == names, 'incorrect manifest file set'
    else:
        assert root != P/'evidence'/kind, 'missing packaged forecast manifest'
        print('No manifest yet, checking unsealed development run')
    present = 0
    for s in sorted(names):
        p = root/s
        if p.name == 'pred.npz' and not p.is_file():
            continue
        if hashes is not None:
            assert sha(p) == hashes[s], s
        present += 1
    return present, len(names)


def acquisition(log, prev, mode, u, y, seed, k):
    n = len(u)
    events = log['checks']
    pools = trace_policy(opaque(seed))
    np.testing.assert_array_equal(u[:3], PILOTS[:n])
    if mode == 'legacy':
        np.testing.assert_array_equal(u[3:], next(pools)[:max(n-3, 0)])
        assert [a for a, _ in events] == [j for j in [1, 2, 3, 6] if j <= n]
        for j, v in events:
            if j <= 3:
                assert v == legacy.precheck(prev['rows'], u[:j], y[:j])
                assert bool(v) == (n == j)
            else:
                assert np.isfinite(v) and (v < .145) == (n == 6)
        assert n in (1, 2, 3, 6, 12)
        assert log['reason'] == ('cap' if n == 12 else 'accurate' if n == 6 else events[-1][1])
        return
    policy, cap = schedule(mode, k)
    auto = policy in ('active', 'random')
    assert n <= cap and (auto or n == cap)
    if auto:
        for j in range(1, min(n, 3)+1):
            match = precheck(prev['rows'], u[:j], y[:j]) == 'match'
            if match:
                assert j == n and not events and log['reason'] == 'repeat'
                return
    assert n >= 3
    pos = 3
    after = None
    reason = 'cap'
    for event in events:
        assert reason == 'cap' and pos == event['n'] and pos < n
        before = event['before']
        if after is not None:
            assert after == before
        after = event['after']
        same = all(before[key] == after[key] for key in ('action','src'))
        assert event['changed'] == (not same)
        pre = precheck(prev['rows'], u[:3], y[:3])
        quick = pos == 3 and pre in ('initial','scale') and before['action'] in EDITS
        end = 4 if quick else (6 if pos < 6 else 9 if pos < 9 else 12)
        pool = next(pools)
        steps = event['gain']['steps']
        assert len(steps) == end - pos
        ids = [s['index'] for s in steps] if policy in ('active','fixed') else list(range(end-pos))
        assert ids == event['ids'] and len(set(ids)) == len(ids)
        assert all(0 <= i < len(pool) for i in ids)
        np.testing.assert_array_equal(u[pos:end], pool[ids])
        pos = end
        surprise = event['surprise']
        assert np.isfinite(surprise) and surprise >= 0
        if auto and pos < cap:
            if quick and same and surprise <= max(.22, 1.75*before['score']):
                reason = 'confirmed'
            elif pos >= 6:
                tol = .14 if pos == 6 else .22
                if after['score'] < tol and surprise < max(1.8*tol,.16):
                    reason = 'predictable'
        assert event['stop'] == reason
    assert pos == n and (reason != 'cap' or n == cap)
    assert log['reason'] == reason
    if events:
        assert after == log['decision']


def check_visit(k, mode, log, prev, state, r, u, y):
    assert digest(prev) == log['before'] and digest(state) == log['after']
    assert log['checksum'] == digest([r,u,y])
    assert state['clock'] == k + 1 and state['mode'] == 'main'
    assert len(state['rows']) <= K and len(state['lex']) <= LIM
    decision = log['decision']
    model = Box.load(log['model'])
    p = Proposal(model, decision['action'], tuple(decision['src']), decision['cost'], decision['score'])
    assert info(p) == decision
    old = {a['id']:a for a in prev['rows']}
    lex = {a['id']:digest(a['op']) for a in prev['lex']}
    for v in [decision, *log.get('options', [])]:
        a, source = v['action'], v['src']
        assert np.isfinite(v['score']) and np.isfinite(v['cost'])
        if a == 'reuse':
            assert len(source) == 1 and lex[source[0]] == v['op']
        elif a in LOCAL:
            assert not source
        else:
            assert a in EDITS + COMPOSE + ('keep',)
            assert len(source) == {'swap':2,'join':4}.get(a,1)
            assert all(i in old for i in source)
            if a == 'keep':
                assert v['key'] == digest(old[source[0]]['model'])
    if mode in ('active','few'):
        # Re-select from recorded risks and costs without fitting the candidates.
        menu = [SimpleNamespace(**q, raw=q, value=lambda q=q:q['cost']+q['score']) for q in log['options']]
        chosen = select(menu)
        assert chosen.raw == decision
        assert {key:q.raw for key,q in controls(menu,chosen).items()} == log['selected']
        assert all(h in {q.op for q in menu if q.action in ('invent','graph','table')} for h in log['added'])
    rows = {b['id']:b for b in state['rows']}
    assert len(rows) == len(state['rows']) == min(K, len(old) + int(decision['action'] != 'keep'))
    assert (k in rows) == (decision['action'] != 'keep')
    for i,b in rows.items():
        if i == k:
            assert digest(b['model']) == decision['key']
            assert (b['act'],b['src']) == (decision['action'],decision['src'])
            np.testing.assert_array_equal(b['u'], u[:3])
            np.testing.assert_array_equal(b['y'], y[:3])
        else:
            assert all(b[key] == old[i][key] for key in ('act','src','model','carrier','u','y'))
    assert len({entry['id'] for entry in state['lex']}) == len(state['lex'])
    for entry in state['lex']:
        i = entry['id']
        assert digest(entry['op']) in (log['added'] if i == k else [lex[i]])


def check(root, kind):
    present,total = files(root,kind)
    count = cost = 0
    for _,mode,c,g in jobs(root,kind):
        d = root/mode/(c+str(g))
        logs, mem = ([json.loads(line) for line in (d/f).read_text(encoding='utf8').splitlines()]
                     for f in ('log.jsonl','memory.jsonl'))
        assert len(logs) == len(mem) == (41 if kind == 'history' else 11)
        prev = Agent().record()
        with np.load(d/'obs.npz', allow_pickle=False) as obs:
            assert len(obs.files) == 3*len(logs)
            for k,(log,state) in enumerate(zip(logs,mem)):
                r,u,y = [obs[str(k)+x] for x in 'ruy']
                n = log['n']
                assert r.shape == (4,5) and u.shape == (n,8,2) and y.shape == (n,8,5)
                assert 1 <= n <= 12 and 4+8*n == log['paid']
                assert all(np.isfinite(z).all() for z in (r,u,y))
                acquisition(log,prev,mode,u,y,seeds(c,g,k),k)
                check_visit(k,mode,log,prev,state,r,u,y)
                prev = state
                count += 1
                cost += log['paid']
    print(f'PASS {kind}: {present}/{total} files present, {count} visits, {cost} vectors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--kind',choices=['history','new'])
    args = parser.parse_args()
    if args.root and not args.kind:
        parser.error('--root requires --kind')
    verify(args.kind != 'history')
    for suite in ([args.kind] if args.kind else ['history','new']):
        check(args.root.resolve() if args.root else P/'evidence'/suite,suite)
