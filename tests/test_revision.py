"""Behavior checks on deterministic callbacks. No benchmark records are needed."""
import unittest

import numpy as np

from cradlewm import guarded, revision
from cradlewm.guarded.guard import audit


def sensor(path):
    state = 0.0
    for speed in path:
        state = 0.88 * state + 0.8 * (speed - 0.6)
    return 110.0 + 13 * state


class RevisionTests(unittest.TestCase):
    def test_two_encounters(self):
        seen = set()

        def measured(path):
            self.assertEqual(path.shape, (41,))
            self.assertNotIn(path.tobytes(), seen)
            seen.add(path.tobytes())
            return sensor(path)

        trial = revision.experiment(measured, *revision.design(45920))
        self.assertEqual(trial.record["paths"], 56)
        self.assertEqual(len(seen), 56)
        query = revision.design(46770)[2]
        np.testing.assert_allclose(trial.predict(query), -trial.predict(query[:, ::-1]))
        self.assertEqual(len(seen), 56)

    def test_quiet_screen(self):
        trial = revision.experiment(lambda _: 100.0, *revision.design(45920), cost_sensitive=True)
        self.assertEqual(trial.record["paths"], 8)
        self.assertEqual(trial.record["reason"], "no_second_investigation")
        self.assertFalse(trial.record["adopted"])

    def test_duplicate_rejected_before_sampling(self):
        args = revision.design(45920)
        args[0][0] = args[0][1]
        with self.assertRaises(ValueError):
            revision.experiment(lambda _: self.fail("Invalid design reached sensor"), *args)

    def test_block_review_occurs_last(self):
        bank, challenge = revision.design(45920)[-2:]
        events = []

        def block(index):
            events.append(index)
            return np.zeros(2)

        def review():
            events.append("review")
            return np.zeros(4)

        _, decision, info = revision.revisit(
            lambda x: np.zeros(len(x)), np.empty((0, 2, 41)), np.empty(0),
            bank, block, challenge, review,
        )
        self.assertEqual(events, list(info["ids"]) + ["review"])
        self.assertEqual(len(set(events)), 5)
        self.assertFalse(decision.accept)


class GuardTests(unittest.TestCase):
    query = np.array([[0, 2, 3, 1], [1, 2, 0, 2]])

    def test_audit_direction(self):
        delta, joint = np.zeros(8), np.full(8, 5.0)
        self.assertTrue(audit(delta, joint, delta)[0])
        self.assertFalse(audit(delta, joint, joint)[0])
        self.assertFalse(audit(delta, delta, delta)[0])

    def test_channel_choice_and_prediction(self):
        for mode, expected in (("guard", -2.93960859), ("joint", -2.94257831), ("delta", -2.93786036)):
            with self.subTest(mode=mode):
                predict, log = guarded.acquire(sensor, mode=mode)
                self.assertEqual(log["calls"], 64 if mode == "guard" else 48)
                self.assertAlmostEqual(predict(self.query)[0], expected, places=6)
                np.testing.assert_allclose(predict(self.query), -predict(self.query[::-1]), atol=1e-9)
                with self.assertRaises(ValueError):
                    predict(self.query + 4)

    def test_growth_review_budget(self):
        for policy, count in ((None, 48), ("eight", 64), ("disagree4", 56), ("uniform4", 56)):
            with self.subTest(policy=policy):
                fit = guarded.experiment(sensor, review=policy)
                self.assertEqual(fit.diagnostics["calls"], count)
                self.assertEqual(fit.accepted is None, policy is None)
                self.assertAlmostEqual(fit.predict(self.query, candidate=True)[0], -2.94348481, places=6)

    def test_invalid_measurement(self):
        for bad in (np.inf, np.nan, [1.0], 1j):
            with self.assertRaises(ValueError):
                guarded.acquire(lambda _: bad)


if __name__ == "__main__":
    unittest.main()
