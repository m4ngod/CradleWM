"""Two eight-stroke fixtures for the frozen transfer trial."""

import numpy as np


def _strokes(source, X):
    """Present each command separately to the last-command transducer."""
    commands = np.asarray(X).reshape(-1, 1, 3)
    histories = np.broadcast_to(commands, (commands.shape[0], 8, 3))
    return np.asarray(source(histories), dtype=np.float64).reshape(len(X), 8)


def make(g, devices):
    """Fit the same pair of fixtures to all sources in group g."""
    rng = np.random.default_rng(int(g))
    clearance = rng.uniform(0.70, 1.40)
    lever = rng.uniform(1.17, 1.32)
    split = int(rng.integers(3, 6))
    span = rng.uniform(5.5, 9.0)
    calibration = rng.uniform(1.05, 1.19) * span / np.sqrt(
        1.0 / split + 1.0 / (8 - split)
    )

    def fit(source, independent):
        def slotted_link(X):
            strokes = _strokes(source, X)
            follower = np.zeros(len(strokes))
            for pin in strokes.T:
                follower = np.clip(follower, pin - clearance, pin + clearance)
            return lever * follower

        def differential_manifold(X):
            pressure = np.tanh(_strokes(source, X) / span)
            reference = pressure[:, :split].mean(axis=1)
            test = pressure[:, split:].mean(axis=1)
            return calibration * (test - reference)

        return source, slotted_link, differential_manifold, independent

    return [fit(source, independent) for source, _, _, independent in devices]
