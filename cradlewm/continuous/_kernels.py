"""Causal feature banks for the continuous, paired-path experiment.

Only support paths determine centers, scales and knots. Each matrix has
one row per path and 16 columns, one per observed support path.
"""
import numpy as np

N_PAIRS = 8
N_SUPPORT = 2 * N_PAIRS
CONTINUOUS = ("short", "full", "nonlinear")
EXTENDED = CONTINUOUS + ("clip", "accumulator", "oscillator")


def _scaled(features):
    """Center each column and fix the mean squared support norm to one."""
    values = features.reshape(len(features), -1)
    values = values - values[:N_SUPPORT].mean(axis=0)
    rms = np.sqrt(max((values[:N_SUPPORT] ** 2).sum(axis=1).mean(), 1e-10))
    return values / rms


def _gaussians(values, gram, rates):
    squares = (values * values).sum(axis=1)
    distance = np.maximum(0.0, squares[:, None] + squares[:N_SUPPORT] - 2 * gram)
    for rate in rates:
        yield np.exp(-rate * distance)


def _continuous(speed, magnitude):
    """Short-window, full-history and nonlinear features."""
    age = np.arange(39, -1, -1, dtype=float)
    cosine = np.cos(np.pi * (np.arange(40) + 0.5)[:, None] * np.arange(5)[None] / 40)

    def features():
        for u in (speed, magnitude):
            yield "short", u[:, -8:], False
            yield "full", u, True
            yield "full", u @ cosine, False
        yield "short", np.column_stack([speed[:, -8:], magnitude[:, -8:] * 3]), False

        # Lag powers model impulse responses with repeated poles.
        for rho in (0.52, 0.73, 0.85, 0.92, 0.965, 1.0):
            decay = rho ** age
            for order in (0, 1):
                weights = decay * (1 + age) ** order
                s = speed @ weights
                a = magnitude @ weights
                yield "full", s, False
                yield "full", a, False
                yield "full", np.column_stack([s, 3 * a]), False
            saturated = [np.tanh(magnitude * t) @ decay for t in (2.0, 8.0, 32.0)]
            yield "nonlinear", np.column_stack(saturated), False
            responses = [speed @ decay, speed ** 2 @ decay, np.maximum(0, speed - 0.6) @ decay]
            yield "nonlinear", np.column_stack(responses), False

        traces = np.stack([r ** age for r in (0.40, 0.70, 0.86, 0.94, 0.98, 1.0)], axis=1)
        for u in (speed, magnitude):
            yield "full", u @ traces, True

        # Weighted time spent near each support-derived velocity or increment.
        for u in (speed, magnitude):
            knots = np.quantile(u[:N_SUPPORT], np.linspace(0.05, 0.95, 12))
            span = max(knots[-1] - knots[0], 1e-3)
            occupation = np.exp(-0.5 * ((u[..., None] - knots) / (0.12 * span)) ** 2)
            for rho in (0.90, 1.0):
                counts = (occupation * (rho ** age)[None, :, None]).sum(axis=1)
                yield "nonlinear", counts, True

    for group, raw, include_gaussian in features():
        z = _scaled(raw)
        gram = z @ z[:N_SUPPORT].T
        yield group, gram
        if include_gaussian:
            for g in _gaussians(z, gram, (0.125, 1.0)):
                yield "nonlinear", g


def _bounded(paths, speed, delta):
    """Explicit engineering priors for hysteresis, friction and resonances."""
    # Written as z = velocity - state, the clipped recurrence is a play
    # operator. Its thresholds are prespecified and shared across objects.
    limits = np.array([0.04, 0.07, 0.11, 0.15, 0.20, 0.26, 0.34, 0.45, 0.60])
    state = np.zeros((len(paths), len(limits)))
    for increment in delta.T:
        state = np.clip(state + increment[:, None], -limits, limits)
    yield "clip", state
    yield "clip", state / limits
    for column in (state / limits).T:
        yield "clip", column
        yield "clip", np.column_stack([column, column * column])

    # A signed bounded target with an activity-dependent relaxation rate.
    center = np.median(paths[:N_SUPPORT, -1])
    rates = np.array([0.03, 0.075, 0.16, 0.32, 0.64, 1.28])
    deviations = abs(delta) - np.median(abs(delta[:N_SUPPORT]))
    for signal in (speed - center, delta, deviations):
        rms = max(0.01, np.sqrt(np.mean(signal[:N_SUPPORT] ** 2)))
        z = np.zeros((len(paths), len(rates)))
        for sample in signal.T:
            a = sample[:, None] / rms
            retention = 1.0 / (1.0 + rates * abs(a))
            z = retention * z + (1.0 - retention) * np.tanh(4 * a)
        for column in z.T:
            yield "accumulator", column
        yield "accumulator", z

    # Use each quadrature pair separately and every frequency together.
    age = np.arange(39, -1, -1)
    frequencies = np.array([0.12, 0.24, 0.36, 0.48, 0.62, 0.85, 1.18])
    for rho in (0.82, 0.91, 0.968):
        modes = (rho * np.exp(1j * frequencies[:, None])) ** age
        out = (speed - center) @ modes.T
        for f in out.T:
            yield "oscillator", np.column_stack([f.real, f.imag])
        yield "oscillator", np.column_stack([out.real, out.imag])


def matrices(support, queries, groups):
    """Return cross-Gram matrices and the log prior mass of each candidate."""
    paths = np.concatenate([support, queries]).reshape(-1, 41)
    speed = 0.5 * (paths[:, 1:] + paths[:, :-1])
    delta = np.diff(paths, axis=1)
    blocks = {name: [] for name in groups}
    if "waveform" in blocks:
        z = _scaled(paths)
        gram = z @ z[:N_SUPPORT].T
        blocks["waveform"] = [gram, (1.0 + gram) ** 2]
        rates = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)
        blocks["waveform"].extend(_gaussians(z, gram, rates))
    if any(g in CONTINUOUS for g in groups):
        for name, gram in _continuous(speed, abs(delta)):
            if name in blocks:
                blocks[name].append(gram)
    if any(g in EXTENDED[3:] for g in groups):
        for name, raw in _bounded(paths, speed, delta):
            if name in blocks:
                z = _scaled(raw)
                blocks[name].append(z @ z[:N_SUPPORT].T)

    # Each group has equal total prior mass regardless of its grid size.
    gram = np.stack([m for block in blocks.values() for m in block])
    log_prior = np.concatenate([np.full(len(b), -np.log(len(b))) for b in blocks.values()])
    return gram, log_prior

