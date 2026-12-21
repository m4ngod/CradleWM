"""Positive and negative controls for attributing a change to one module.

Every query resets a two-coordinate device, applies a (T, 2) action array
and returns five noiseless terminal readings. Channel order is permuted
within each group and is unchanged across queries and changes. The evaluator
must keep name, group, cause, permutation and anchor status from the learner.
No channel contains a cause label. There is no extra query in a positive
control. One of four redundant y readings instead measures a mixture of x
and y. Both interventions use the same source in each pair.

For the state test, x(T) = x(0) + k sum_t u[t,0]. The first change sets
x(0) = d. The second keeps x(0) = 0 and adds d to the x sensor. The state
integrator has no damping, so the difference persists even on long runs.
For the law test, x starts at zero and x(t+1) = r x(t) + k u[t,0].
Doubling k or doubling the x sensor gain gives exactly the same x reading.
The independent y coordinate is unchanged. Consequently the two causes
give identical outputs at every possible history in the negative control.
Even an adaptive experiment cannot separate them. With the same noise and
learner randomness it will choose the same histories by induction. Score
balanced causes, report abstentions, and pair the two cases in each group.

In a positive control the additional x dependence makes the outputs differ
on the empty sequence (state) or the single action (1, 0) (law). This proves
distinguishability of the two hypotheses under the stated intervention
constraints. It does not identify unique latent coordinates.

Run python -B ambiguity.py to check these sensor identities independently
of the learning algorithm. Inputs can include empty histories.
"""

import operator
import numpy as np


def _sensor(order, response, x0, drive, read_gain, bias, mix):
    """Compute the integrated displacement separately from its calibration."""
    def observe(actions):
        u = np.asarray(actions, dtype=np.float64)
        if u.ndim == 1 and not u.size:
            u = u.reshape(0, 2)
        if (u.ndim != 2 or u.shape[1] != 2 or not np.isfinite(u).all()
                or (np.abs(u) > 1.).any()):
            raise ValueError("Expected a finite (T, 2) array in [-1,1]")
        sx, sy = response(u)
        x = x0 + drive * sx
        y = sy
        return np.array([read_gain*x + bias, y, -.82*y, 1.21*y,
                         -.71*y + mix*x])[order]
    return observe


def _pair(params, name, anchored):
    order, offset, drive, retention, other_drive, other_retention = params
    r = 1.0 if name == "state" else retention

    def response(u):
        # Factor out the drive before the last multiplication. A factor of
        # two then commutes with the sensor scale even in binary arithmetic.
        sx = sy = 0.
        for ux, uy in u:
            sx = r*sx + ux
            sy = other_retention*sy + uy
        return sx, other_drive*sy

    def build(x0=0., motor=1., gain=1., bias=0.):
        return _sensor(order, response, x0, motor*drive, gain, bias,
                       1.0 if anchored else 0.)

    if name == "state":
        a, b = build(x0=offset), build(bias=offset)
    else:
        a, b = build(motor=2.), build(gain=2.)
    return name, anchored, build(), a, b


def make(g):
    """Return four tuples (cause_a, anchored, baseline, change_a, change_b).

    Cause b is a calibration change in all pairs. A single random permutation
    is reused within one group. Use the same noise and learner seeds for a,b.
    """
    g = operator.index(g)
    if not 0 <= g < 16:
        raise ValueError("Group outside 0..15")
    rng = np.random.default_rng([150051, g])
    order = rng.permutation(5)
    offset = rng.choice([-1., 1.])*rng.uniform(1.35, 2.05)
    params = (order, offset, rng.uniform(.95, 1.28), rng.uniform(.65, .84),
              rng.uniform(1.25, 1.60), rng.uniform(.72, .86))
    return [_pair(params, name, anchored) for name in ("state", "law")
            for anchored in (False, True)]


def _check():
    trials = 0
    margins = {"state": [], "law": []}
    for g in range(16):
        cases = make(g)
        rng = np.random.default_rng([150052, g])
        paths = [np.empty((0, 2)), np.array([[1., 0.]]), np.ones((16, 2))]
        paths += [rng.uniform(-1., 1., (int(t), 2))
                  for t in rng.integers(1, 49, size=64)]
        for i in (0, 2):
            name, neg, f0, a, b = cases[i]
            label, pos, h0, c, d = cases[i+1]
            assert not neg and pos and label == name
            witness = paths[int(name == "law")]
            change = c(witness) - d(witness)
            assert np.count_nonzero(change) == 1
            common = change == 0
            margins[name].append(float(np.max(np.abs(change))))
            assert np.count_nonzero(b(witness)-f0(witness)) == 1
            assert np.count_nonzero(d(witness)-h0(witness)) == 1
            assert np.count_nonzero(c(witness)-h0(witness)) == 2
            for actions in paths:
                y = a(actions)
                assert y.shape == (5,) and np.isfinite(y).all()
                np.testing.assert_array_equal(y, b(actions))
                np.testing.assert_array_equal(y, a(actions))
                np.testing.assert_array_equal(f0(actions)[common], h0(actions)[common])
                np.testing.assert_array_equal(b(actions)[common], d(actions)[common])
                np.testing.assert_array_equal((d(actions)-h0(actions))[~common], np.zeros(1))
                trials += 1
            # An adaptive toy policy with shared sensor noise checks the
            # coupling argument without relying on any Stage 15 model.
            def adaptive(f):
                shared = np.random.default_rng([150053, g, i])
                history = np.empty((0, 2))
                trace = []
                for t in range(24):
                    read = f(history) + shared.normal(0., .08, 5)
                    new = np.tanh(read[[t % 5, (t+2) % 5]])
                    history = np.vstack((history, new))
                    trace.append(np.r_[new, read])
                return np.array(trace)
            np.testing.assert_array_equal(adaptive(a), adaptive(b))
    assert min(margins["state"]) >= 1.35 and min(margins["law"]) >= .95
    print("Exact negative-control checks:", trials)
    print("Coupled adaptive traces equal:", 32)
    print("Positive-control minimum absolute gaps:",
          {k: round(min(v), 6) for k, v in margins.items()})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    _check()
