"""Fluid packet shapers with reset at the beginning of each command history."""

import numpy as np


def make(g):
    """Return five deterministic terminal observation functions for one plant group."""
    if g not in range(8):
        raise ValueError("group must be in 0..7")
    # Independent variations in the link, load, and telemetry time constant.
    a, b, c = (1 if g & bit else -1 for bit in (1, 2, 4))
    load = .77 + .04 * a
    rate = .64 + .04 * b
    peak = 1.34 + .04 * c
    reserve = .72 + .08 * b
    decay = .73 + .04 * c
    threshold = .74 + .06 * a

    def commands(u):
        u = np.asarray(u, dtype=float)
        if u.ndim != 3 or u.shape[2] != 2:
            raise ValueError("expected a (batch, time, 2) array")
        return u.transpose(1, 2, 0)

    def drive(x, y):
        return 1 + load * x * (1 + .15 * y), 1 + rate * y

    def simple(u):
        steps = commands(u)
        zero = np.zeros(steps.shape[2])
        queue = mean = zero
        offered = sent = refill = 1 + zero
        for x, y in steps:
            offered, refill = drive(x, y)
            # A short-lived class abandons most unsent work between slots.
            work = offered + .27 * queue
            sent = np.minimum(work, refill)
            queue = work - sent
            mean = (.54 + .04 * c) * mean + (.46 - .04 * c) * queue
        return np.stack((2.2 * (offered - 1), 2.7 * (sent - .8),
                         2.6 * (queue - .28), 4.3 * (mean - .28),
                         2.6 * (refill - 1)), axis=1)

    def shaper(u, elastic):
        steps = commands(u)
        zero = np.zeros(steps.shape[2])
        credit = reserve + zero
        queue = mean = zero
        sent = throughput = refill = 1 + zero
        for x, y in steps:
            offered, refill = drive(x, y)
            work = queue + offered
            balance = credit + refill
            # The elastic shaper can borrow against future refills, but only
            # after a backlog has persisted into the next slot. Debt survives
            # an empty queue and must be paid before normal service resumes.
            limit = np.clip(1.25 * (queue - threshold), 0, .95) if elastic else 0.
            sent = np.minimum(np.minimum(work, peak), np.maximum(balance + limit, 0))
            credit = np.minimum(reserve, balance - sent)
            queue = np.minimum(3.5, work - sent)
            mean = decay * mean + (1 - decay) * queue
            throughput = .62 * throughput + .38 * sent
        # The token balance itself is not reported.
        return (1.55 * (queue - .55), 2.1 * (mean - .42),
                2.8 * (sent - .94), 5.3 * (throughput - .94),
                2.7 * (refill - 1))

    def strict(u):
        return np.stack(shaper(u, False), axis=1)

    def elastic(u):
        return np.stack(shaper(u, True), axis=1)

    def remixed(u):
        q, m, s, t, r = shaper(u, False)
        # Two plane rotations followed by a signed permutation, preserving
        # total sensor power while changing the meaning of every channel.
        return np.stack((-.8 * s + .6 * m, .6 * q + .8 * r, -t,
                         .8 * m + .6 * s, -.8 * q + .6 * r), axis=1)

    def alternate(u):
        # A feedback-controlled splitter, with a damped oscillation of the
        # route imbalance and a slow estimate of the squared tracking error.
        steps = commands(u)
        p = v = error = x = y = np.zeros(steps.shape[2])
        for x, y in steps:
            v = (.61 + .04 * b) * v + (.48 + .04 * a) * (x - p) + (.22 + .03 * c) * y
            p = np.tanh(p + v)
            error = .66 * error + .34 * (x - p) ** 2
        return np.stack((2.25 * p, 2.5 * v, 6.6 * (error - .22),
                         1.55 * (y - p), 1.7 * (x + .5 * v)), axis=1)

    return [simple, strict, elastic, remixed, alternate]
