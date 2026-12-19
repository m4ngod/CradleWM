"""Run python -B selftest.py in this directory. No evaluation groups."""
import numpy as np
from pathlib import Path
import json, hashlib
import worlds


def test():
    scales = []
    noises = []
    for g in range(10000,10128):
        cases = worlds.make(g)
        assert len(cases)==5 and cases[-1]['name']=='stable'
        assert len({v['name'] for v in cases})==5
        rms = []
        for j, v in enumerate(cases):
            assert set(v)=={'name','x','y','noise'}
            x, y, n = v['x'], v['y'], v['noise']
            assert x.shape==(512,8,3) and y.shape==n.shape==(512,)
            assert np.max(abs(x))<=1.
            assert np.unique(x.reshape(512,-1),axis=0).shape[0]==512
            assert np.isfinite(y+n).all()
            if j<4:
                assert y[:192].std() > .6
                rms.append(np.sqrt(np.mean(y[208:464]**2)))
            else:
                assert np.all(y==0.)
            noises.append(n)
        scales.append(rms)
    scales=np.asarray(scales)
    assert np.all(np.mean((scales>3.) & (scales<6.),axis=0)>.70)
    assert np.all(abs(np.median(scales,axis=0)-4.5)<.55)
    assert abs(np.std(noises)-.35*np.sqrt(2.))<.003
    assert np.array_equal(worlds.make(11000)[0]['y'],worlds.make(11000)[0]['y'])


if __name__=='__main__':
    p = Path(__file__).resolve().parent
    if (p/'lock.json').is_file():
        for k, digest in json.loads((p/'lock.json').read_text()).items():
            assert hashlib.sha256((p/k).read_bytes()).hexdigest()==digest
    test()
    print('Development self-test passed.')
