"""Stage 11-B competitors with one shared fit, one review and no task metadata."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

_PRIOR = Path(__file__).resolve().parents[1] / 'prior'
_path = sys.path[:]
try:
    sys.path.insert(0, str(_PRIOR))
    import cradle11 as c11
    import incumbent
    import invent
    import houdini
    from follow import derive
    for _module in (c11, incumbent, invent, houdini, derive):
        if not Path(_module.__file__).resolve().is_relative_to(_PRIOR):
            raise ImportError(f'Expected {_module.__name__} from {_PRIOR}')
finally:
    sys.path[:] = _path


def _copy(record):
    """Normalize the trees, integer indices, and weights for ordinary JSON."""
    return json.loads(json.dumps(record, allow_nan=False, default=lambda v: v.tolist()))


def fit(x, y, review_x, source=None):
    """Return a one-use callback submit(review_y). See README.md for arm names."""
    start = perf_counter()
    x, y, rx = c11._check(x, 48), c11._labels(y, 48), c11._check(review_x, 16)
    if len(np.unique(np.concatenate((x, rx)).reshape(64, -1), axis=0)) != 64:
        raise ValueError('Use distinct fitting and review histories.')
    source = {} if source is None else source
    broad = source.get('all', {})
    times = {}

    def cost(key, fn, *args):
        tick = perf_counter()
        model = fn(*args)
        times[key] = perf_counter() - tick
        return model

    # Same 36/12 route and independent refits as cradle11.prepare(mode='auto').
    previous = cost('prior_fit', incumbent.fit, x, y)
    graph, info = cost('graph_fit', invent.train, x, y, previous)
    prefix = cost('serial_prefix', invent.search, x[:36], y[:36], True)
    serial_error = invent.error(prefix.predict, x[36:], y[36:])
    graph_auto = info['forecast_error'] < serial_error
    auto = graph if graph_auto else cost('serial_refit', invent.search, x, y, True)
    cold = cost('h_fit', houdini.fit, x, y)

    # Equal source artifacts, including copies after serialization, need only one fit.
    rules = {None: graph}
    neural = {None: cold}

    def bind(e):
        if e is None:
            return graph
        key = json.dumps(e, sort_keys=True)
        if key not in rules:
            ed = dict(e, tree=invent.load_tree(e['tree']))
            rules[key] = cost(f'bind_{len(rules)}', derive.install,
                              ed, graph, x, y, 'induced')
        return rules[key]

    def reuse(h):
        if h is None:
            return cold
        key = json.dumps(h, sort_keys=True)
        if key not in neural:
            neural[key] = cost(f'h_source_{len(neural)}', houdini.fit, x, y, h)
        return neural[key]

    edited = bind(source.get('edit'))
    edited_all = bind(broad.get('edit'))
    trained = reuse(source.get('h'))
    trained_all = reuse(broad.get('h'))
    unguarded = reuse(source.get('raw_h'))
    candidates = dict(cwm11=auto.predict, h=cold.predict, open=graph.predict,
                      h_transfer=trained.predict, rule11=edited.predict,
                      h_all=trained_all.predict, rule_all=edited_all.predict)
    offered = {k: fn(rx).copy() for k, fn in candidates.items()}
    prior = previous.full(rx).copy()
    used = False
    times['before_review'] = perf_counter() - start

    def submit(review_y):
        nonlocal used
        if used:
            raise RuntimeError('Review already consumed')
        ry = c11._labels(review_y, 16)
        used = True
        tick = perf_counter()
        zeros = np.zeros(16)
        ok = incumbent.duel(prior, zeros, ry)
        b = prior if ok else zeros
        base = previous.full if ok else c11._zero
        won = {k: bool(incumbent.duel(p, b, ry)) for k, p in offered.items()}
        out = {k: fn if won[k] else base for k, fn in candidates.items()}
        out.update(old=base, raw_old=previous.full, raw_h=cold.predict,
                   raw_h_transfer=unguarded.predict)
        broad_win = {k: bool(incumbent.duel(offered[k], zeros, ry)) for k in ('open', 'h')}
        edit = derive.propose(graph, x, y) if won['open'] or broad_win['open'] else None
        weights = cold.export()
        out['source'] = _copy(dict(
            edit=edit if won['open'] else None, h=weights if won['h'] else None,
            all=dict(edit=edit if broad_win['open'] else None,
                     h=weights if broad_win['h'] else None), raw_h=weights))
        times['review'] = perf_counter() - tick
        out['log'] = _copy(dict(
            timing=times, auto='graph' if graph_auto else 'serial',
            graph_error=info['forecast_error'], serial_error=serial_error,
            prior_nonzero=bool(ok), won=won, admitted_zero=broad_win,
            rule_available=source.get('edit') is not None,
            rule_all_available=broad.get('edit') is not None,
            h_available=source.get('h') is not None,
            h_all_available=broad.get('h') is not None,
            h_reused=trained.reused, h_all_reused=trained_all.reused,
            raw_h_reused=unguarded.reused,
            source_multibranch=bool(edit and edit['fork'])))
        return out

    return submit

