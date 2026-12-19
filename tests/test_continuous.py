"""End-to-end protocol checks and synthetic regression fixtures."""
import unittest

import numpy as np

from cradlewm import agent
from cradlewm.continuous import METHODS, learn, predict


def reading(v):
    # A deterministic numeric callback used only to exercise the interface.
    value = 0.0
    for speed in (v[1:] + v[:-1]) * 0.5:
        value = 0.9 * value + 0.1 * speed
    return 120.0 + 25.0 * value


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5301)
        self.x = agent.pairs(rng, 8)
        self.q = agent.pairs(rng, 3)
        self.y = rng.normal(48.0, 2.7, (8, 2))

    def test_frozen_readers_and_ablations(self):
        # Synthetic fixture evaluated with both original research readers.
        # The inputs above contain no empirical measurements.
        expected = {
            "bounded": [0.105883322371, 0.882509311806, 4.27231077121],
            "continuous": [0.27320701679, 0.663868012358, 3.98479509784],
            "omit_clip": [0.105883329413, 0.882509345523, 4.27231079537],
            "omit_accumulator": [0.105883322371, 0.882509311806, 4.27231077121],
            "omit_oscillator": [0.27320700763, 0.663867977617, 3.98479507412],
            "new_only": [-1.78787789503, 3.35708062016, 7.52639880399],
            "difference_only": [-0.440991615519, 1.39095940555, 5.35261302301],
            "always_levels": [0.395385233715, 0.62473470378, 3.70031874861],
            "short": [14.2214421918, -9.33173804265, 2.15158324348],
            "additive": [-0.718847220944, 2.30938903733, 9.01106920952],
            "waveform_gp": [0.268455468449, 0.273005438119, 2.12626422559],
        }
        self.assertEqual(set(METHODS), set(expected))
        for name, values in expected.items():
            with self.subTest(method=name):
                result = predict(self.x, self.y, self.q, method=name)
                np.testing.assert_allclose(result, values, rtol=1e-7, atol=1e-8)

    def test_query_and_support_symmetries(self):
        for name in ("bounded", "continuous"):
            with self.subTest(method=name):
                def call(s, y, q):
                    return predict(s, y, q, method=name)

                x, y, q = self.x, self.y, self.q
                ref = call(x, y, q)
                np.testing.assert_allclose(call(x, y, q[:, ::-1]), -ref, atol=1e-9)
                np.testing.assert_allclose(call(x, y, q[:1]), ref[:1], atol=1e-9)
                np.testing.assert_allclose(call(x[:, ::-1], y[:, ::-1], q), ref, atol=1e-9)
                np.testing.assert_allclose(call(x[::-1], y[::-1], q), ref, atol=1e-9)
                np.testing.assert_allclose(call(x, y + 25, q), ref, atol=1e-9)
                repeated = np.repeat(q[:, :1], 2, axis=1)
                np.testing.assert_allclose(call(x, y, repeated), 0, atol=1e-9)

    def test_pairwise_shifts_only_cancel_in_difference_reader(self):
        offsets = np.arange(8)[:, None] * 12.0

        def forecast(method, delta):
            return predict(self.x, self.y + delta, self.q, method=method)

        np.testing.assert_allclose(
            forecast("difference_only", offsets), forecast("difference_only", 0), atol=1e-9
        )
        self.assertFalse(np.allclose(forecast("bounded", offsets), forecast("bounded", 0)))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            predict(self.x, self.y, self.q, method="unknown")
        with self.assertRaises(ValueError):
            predict(self.x, self.y[:, :1], self.q)
        with self.assertRaises(ValueError):
            predict(self.x, self.y, self.q[:0])
        with self.assertRaises(ValueError):
            predict(self.x[:7], self.y, self.q)
        self.y[1, 0] = np.nan
        with self.assertRaises(ValueError):
            predict(self.x, self.y, self.q)


class EncounterTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4819)
        self.warm = agent.prep(rng, 1)[0]
        self.bank = agent.pairs(rng, 256)
        self.review = agent.pairs(rng, 4)
        self.q = agent.pairs(rng, 5)

    def test_silent_alarm(self):
        forecast, trace = learn(self.warm, self.bank, self.review, lambda path: 100.0)
        self.assertEqual(trace["calls"], 8)
        self.assertFalse(trace["alarm"])
        self.assertFalse(trace["adopted"])
        np.testing.assert_array_equal(forecast(self.q), np.zeros(5))

    def test_review_is_held_out_and_queries_are_free(self):
        for name in ("continuous", "bounded"):
            with self.subTest(method=name):
                history = []

                def measure(path):
                    history.append(path.copy())
                    value = reading(path)
                    path.fill(0)  # The reader must isolate its own copy.
                    return value

                forecast, trace = learn(self.warm, self.bank, self.review, measure, method=name)
                self.assertEqual(trace["calls"], 32)
                self.assertTrue(trace["adopted"])
                self.assertEqual(len(set(trace["indices"])), 8)
                selected = self.bank[trace["indices"]]
                np.testing.assert_array_equal(history[:8], self.warm)
                np.testing.assert_array_equal(history[8:24], selected.reshape(16, 41))
                np.testing.assert_array_equal(history[24:], self.review.reshape(8, 41))
                obs = np.array([reading(v) for v in history[8:24]]).reshape(8, 2)
                direct = predict(selected, obs, self.q, method=name)
                np.testing.assert_allclose(forecast(self.q), direct, atol=1e-9)
                np.testing.assert_allclose(forecast(self.q[:, ::-1]), -direct, atol=1e-9)
                self.assertEqual(len(history), 32)

    def test_failed_review_retains_zero(self):
        count = 0

        def measure(v):
            nonlocal count
            count += 1
            return reading(v) if count <= 24 else 100.0

        forecast, trace = learn(self.warm, self.bank, self.review, measure)
        self.assertTrue(trace["alarm"])
        self.assertFalse(trace["adopted"])
        self.assertEqual(count, 32)
        np.testing.assert_array_equal(forecast(self.q), np.zeros(5))

    def test_bad_design_rejected_before_first_reading(self):
        with self.assertRaises(ValueError):
            learn(self.warm, self.bank, self.bank[:4], self.fail)
        self.review[0, 1, -1] += 0.1
        with self.assertRaises(ValueError):
            learn(self.warm, self.bank, self.review, self.fail)


if __name__ == "__main__":
    unittest.main()

