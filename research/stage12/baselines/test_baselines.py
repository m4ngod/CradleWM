"""Compare adapters to the frozen entry points on development-only fixtures."""
import json
import numpy as np
from . import c11, fit, incumbent, houdini


def run():
    nchecked = 0
    seen = set()
    snapshots = []
    rng = np.random.default_rng(9966)
    for j in range(4):
        x = rng.uniform(-1, 1, (64, 8, 3))
        tx = rng.uniform(-1, 1, (256, 8, 3))
        d = np.diff(x, axis=1)
        if j == 0:
            y = (d[:, :, 0] * d[:, :, 1]).sum(1)
        elif j == 1:
            y = (d[:, :, 1] * d[:, :, 2]).sum(1) + rng.normal(0., .495, len(x))
        elif j == 2:
            y = np.zeros(len(x))
        else:
            y = 5.6 * np.sin(1.35 * x[:, :, 2]).mean(1) + rng.normal(0., .495, len(x))
        X, Y, rx, ry = x[:48], y[:48], x[48:], y[48:]
        if j == 0:
            s = {}
        else:
            s = json.loads(snapshots[0])
            if j == 3:
                # Use the zero-guarded deposit in the strict slot to test routing
                # with an actual source even when the previous model is very good.
                s.update(s['all'])
                s['all'] = dict(edit=None, h=None)
        before = json.dumps(s, sort_keys=True)
        submit = fit(X, Y, rx, source=s if s else None)
        out = submit(ry)
        try:
            submit(ry)
        except RuntimeError:
            pass
        else:
            raise AssertionError('review reused')
        snapshots.append(json.dumps(out['source'], allow_nan=False))
        json.dumps(out['log'], allow_nan=False)
        seen.add(out['log']['auto'])
        assert before == json.dumps(s, sort_keys=True)
        if j == 0:
            assert out['source']['all']['edit'] and out['source']['all']['h']
            assert out['source']['raw_h'] == out['source']['all']['h']

        def equal(k, pred):
            nonlocal nchecked
            np.testing.assert_array_equal(out[k](tx), pred)
            nchecked += 1

        for k, mode, edit in (
            ('cwm11', 'auto', None), ('open', 'open', None),
            ('rule11', 'induced', s.get('edit')),
            ('rule_all', 'induced', s.get('all', {}).get('edit')),
        ):
            model = c11.prepare(X, Y, rx, mode=mode, edit=edit)(ry)
            equal(k, model.predict(tx))
            if mode == 'open':
                assert json.loads(json.dumps(model.edit)) == out['source']['edit']
        prior = incumbent.fit(X, Y).full
        zeros = np.zeros(16)
        use_old = incumbent.duel(prior(rx), zeros, ry)
        base = prior if use_old else c11._zero
        equal('old', base(tx))
        equal('raw_old', prior(tx))
        for k, source in (
            ('h', None), ('h_all', s.get('all', {}).get('h')),
            ('h_transfer', s.get('h')), ('raw_h_transfer', s.get('raw_h')),
        ):
            model = houdini.fit(X, Y, source)
            if k == 'raw_h_transfer':
                equal(k, model.predict(tx))
                continue
            win = incumbent.duel(model.predict(rx), base(rx), ry)
            equal(k, model.predict(tx) if win else base(tx))
            if k == 'h':
                equal('raw_h', model.predict(tx))
                assert out['source']['h'] == (model.export() if win else None)
        print('Fixture', j, out['log']['auto'], 'adapter seconds',
              round(out['log']['timing']['before_review'], 3), flush=True)
    assert seen == {'graph', 'serial'}
    print('Exact comparisons on 256 histories each:', nchecked)


if __name__ == '__main__':
    run()

