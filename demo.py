"""One object, two fresh encounters, then entirely new test paths."""
import numpy as np
from cradlewm import CradleWM, agent


def endpoint(path):
    means = (path[1:] + path[:-1]) * 0.5
    return 102 + 6 * (np.maximum(0, means - .64) @ (.88 ** np.arange(39, -1, -1)))


rng = np.random.default_rng(6103)
model = CradleWM()
for turn in (1, 2):
    report = model.update(agent.prep(rng, 1)[0], agent.pairs(rng, 256),
                          agent.pairs(rng, 4), lambda v: endpoint(v) + rng.normal(0, .35))
    print(turn, report.decision)
test = agent.pairs(rng, 40)
truth = np.array([endpoint(a) - endpoint(b) for a, b in test])
print("Held-out contrast MAE (mm)", np.mean(np.abs(model.predict(test) - truth)))
