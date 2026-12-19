"""Behavioral checks for the paired-experiment APIs."""
import unittest

import numpy as np

from cradlewm.learning import (
    diagnose, learn, learn_clock, learn_diagnostic, learn_revised, select_clock,
)


def early_sensor(paths):
    # An endpoint that depends on an early action only.
    return 100.0 * paths[:, 6]


class ExperimentLearningTests(unittest.TestCase):
    def setUp(self):
        self.pair = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])

    def test_original_diagnosis_and_both_readers(self):
        trace = diagnose(early_sensor)
        self.assertEqual(trace["pairs"], 32)
        self.assertEqual(trace["flags"], [True, False, False])
        self.assertEqual(trace["target"], 0)
        self.assertTrue(trace["supported"])
        for soft in (True, False):
            with self.subTest(soft=soft):
                predict, result = learn_diagnostic(early_sensor, soft=soft)
                np.testing.assert_array_equal(result["words"], trace["words"])
                self.assertTrue(np.isfinite(predict(self.pair)).all())
                np.testing.assert_allclose(predict(self.pair[::-1]), -predict(self.pair), atol=1e-8)

    def test_cost_and_measurement_budget(self):
        for policy in (learn, learn_revised):
            for cost, limit in ((0.0, 32), (1.0, 24)):
                with self.subTest(policy=policy.__name__, price=cost):
                    calls = []

                    def sensor(paths):
                        self.assertEqual(paths.shape, (2, 41))
                        self.assertLess(len(calls), limit)
                        calls.append(paths.copy())
                        return early_sensor(paths)

                    predict, trace = policy(sensor, price=cost)
                    self.assertEqual(len(calls), limit)
                    self.assertEqual(trace["pairs"], limit)
                    np.testing.assert_array_equal(trace["flags"], [True, False, False])
                    # Returned diagnostic arrays are safe for the caller to edit.
                    trace["words"][:] = 0
                    trace["gestures"][:] = 0
                    q = np.stack([self.pair, self.pair[::-1], self.pair[[0, 0]]])
                    values = predict(q)
                    self.assertLess(values[0], -10.0)
                    self.assertAlmostEqual(values[0], -values[1], places=7)
                    self.assertAlmostEqual(values[2], 0.0, places=7)
                    np.testing.assert_allclose(predict(self.pair), values[:1], atol=1e-8)
                    self.assertEqual(len(calls), limit)

    def test_time_reference_threshold_and_zero_fallback(self):
        data = np.full(4, 3.0)
        proposals = np.stack([-data, data, 2 * data])
        self.assertEqual(select_clock(data, proposals), "prefix")
        self.assertEqual(select_clock(2 * data, proposals), "suffix")
        self.assertEqual(select_clock(-data, proposals), "native")
        self.assertEqual(select_clock(np.zeros(4), proposals), "zero")
        # Winning by an arbitrarily small amount is insufficient for a switch.
        self.assertEqual(select_clock(data, np.stack([data + 0.01, data, -data])), "native")

    def test_time_reference_uses_four_long_trials(self):
        lengths = []

        def sensor(paths):
            lengths.append(paths.shape[1])
            return early_sensor(paths)

        predict, trace = learn_clock(sensor)
        self.assertEqual(trace["clock"], "prefix")
        self.assertEqual(trace["actions_per_side"], 128)
        self.assertEqual(trace["calibration_words"].shape, (4, 2, 8))
        for length in (6, 8):
            extended = np.column_stack([self.pair, self.pair[:, :length-4]])
            np.testing.assert_allclose(predict(extended), predict(self.pair))
        self.assertEqual(lengths, [41] * 24 + [77] * 4)

    def test_invalid_calls(self):
        with self.assertRaises(ValueError):
            learn(early_sensor, price=-0.1)
        with self.assertRaises(ValueError):
            diagnose(lambda _: (np.nan, 0.0))
        with self.assertRaises(ValueError):
            learn_revised(lambda _: (1.0,))
        with self.assertRaises(ValueError):
            select_clock(np.zeros(4), np.zeros((3, 3)))
        predict, _ = learn(early_sensor)
        for bad in (self.pair * 2, self.pair.astype(float), self.pair[:, :3], []):
            with self.assertRaises(ValueError):
                predict(bad)


if __name__ == "__main__":
    unittest.main()
