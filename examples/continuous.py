"""A reproducible, sensor-free example of the matched-path interface.

From an installed checkout run: python examples/continuous.py
"""
import numpy as np

from cradlewm import agent
from cradlewm.continuous import learn


def synthetic_reading(path):
    """An illustrative scalar response in mm, reset independently per call."""
    weights = 0.9 ** np.arange(39, -1, -1)
    speeds = (path[1:] + path[:-1]) / 2
    return 120.0 + 2.5 * (speeds @ weights)


def main():
    rng = np.random.default_rng(4819)
    warm = agent.prep(rng, 1)[0]
    pool = agent.pairs(rng, 256)
    review = agent.pairs(rng, 4)
    queries = agent.pairs(rng, 3)
    for method in ("continuous", "bounded"):
        forecast, trace = learn(warm, pool, review, synthetic_reading, method=method)
        print(method, trace["calls"], "readings, adopted =", trace["adopted"])
        print("Predicted left-minus-right differences (mm)", forecast(queries))


if __name__ == "__main__":
    main()

