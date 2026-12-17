import unittest
from unittest.mock import patch
import numpy as np

import cradlewm as cwm
from cradlewm import agent


def design(seed):
    r = np.random.default_rng(seed)
    return agent.prep(r, 1)[0], agent.pairs(r, 32), agent.pairs(r, 4)


def read(v):
    return 75 * v[-8] + 10 * v[-6]


class Competition(unittest.TestCase):
    def test_strict(self):
        y = np.array([10., 10., 10., 10.])
        self.assertFalse(cwm.decide(y, y, y).accept)
        self.assertFalse(cwm.decide(y, y - 1, y, triggered=False).accept)
        self.assertFalse(cwm.decide(y - 1, y - 1, y).accept)
        # SSE=4 against 5 is exactly at the 20 percent margin.
        self.assertFalse(cwm.decide(y - 1, y - [2, 1, 0, 0], y).accept)
        self.assertTrue(cwm.decide(y - 1, y - [2, 1, 1, 0], y).accept)
        self.assertFalse(cwm.decide(-y, 3*y, y).accept)
        self.assertEqual(cwm.decide(y*.8, y*.99, y).reason, 'incumbent_retained')
        self.assertFalse(cwm.decide(y*0, y*0, y*0).accept)

    def test_zero_parity(self):
        r = np.random.default_rng(524)
        for _ in range(500):
            p = r.normal(size=4) * 3
            y = p + r.normal(size=4) * 3
            self.assertEqual(agent.confirm(p,y)[-1], cwm.decide(p,np.zeros(4),y).accept)

    def test_bad_inputs(self):
        for x in [[], [np.nan], [np.inf], [[2.]]]:
            with self.assertRaises(ValueError):
                cwm.decide(x, x, x)
        with self.assertRaises(ValueError):
            cwm.decide([1], [1,1], [1])
        for kw in [dict(sigma=0),dict(z_min=-1),dict(min_gain=1)]:
            with self.assertRaises(ValueError):
                cwm.decide([1], [0], [1], **kw)

    def test_no_alarm(self):
        model = cwm.CradleWM()
        values = []
        r = model.update(*design(2), lambda v: values.append(1) or 10.)
        self.assertIsNone(r.decision)
        self.assertEqual(len(values), 8)
        with self.assertRaises(ValueError):
            model.update(*design(2), read)

    def test_commit_order_and_retention(self):
        m = cwm.CradleWM()
        def exact(paths):
            return np.array([read(a) - read(b) for a,b in paths])
        with patch('cradlewm.learner.fit_candidate', return_value=exact):
            r = m.update(*design(3), read)
        self.assertTrue(r.decision.accept)
        counts = []
        def measure(v):
            counts.append(1)
            return read(v)
        def weak(paths):
            self.assertEqual(len(counts), 24)
            return .95 * exact(paths)
        with patch('cradlewm.learner.fit_candidate', return_value=weak):
            r2 = m.update(*design(4), measure)
        self.assertFalse(r2.decision.accept)
        self.assertEqual(len(counts), 32)
        self.assertEqual(len(m.history), 2)
        v = design(5)[-1]
        np.testing.assert_array_equal(m.predict(v), exact(v))

    def test_actual_fit_and_invalid_path(self):
        model = cwm.CradleWM()
        w,v,h = design(99)
        review = model.update(w,v,h,read)
        self.assertEqual(len(set(review.selected)),8)
        self.assertEqual(review.decision.n,4)
        w,v,h = design(100)
        h[0] = v[1,::-1]
        with self.assertRaises(ValueError):
            model.update(w,v,h,read)
        with self.assertRaises(ValueError):
            model.update(*design(101),lambda v: np.nan)
        self.assertEqual(len(model.history),1)


if __name__ == '__main__':
    unittest.main()
