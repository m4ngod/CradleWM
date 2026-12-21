"""Causal system identification baseline. NumPy only. See sysid16.md."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _menu():
    for lifting in ("linear", "square"):
        for ridge in (.035, .8, 4.):
            yield ("FIR", 8, lifting, ridge)
    for p in (1, 2, 3, 4):
        for lifting in ("linear", "square", "bilinear", "quadratic"):
            for ridge in (.05, 1.25):
                yield ("ARX", p, lifting, ridge)
    for p in (1, 2):
        for width in (.55, 1.4, 3.):
            yield ("KARX", p, "linear", width)


def _ridge(x, y, a):
    # Free intercept, standardized covariates with a scale floor.
    center = x.mean(0)
    scale = np.maximum(x.std(0), .18)
    xx = (x-center)/scale
    v = np.linalg.solve(xx.T@xx + a*np.eye(x.shape[1]), xx.T@(y-y.mean(0)))
    w = v/scale[:, None]
    return w, y.mean(0)-center@w


def _lift(u, basis):
    if basis == "linear":
        return u
    return np.concatenate((u, u*u, (u[..., 0]*u[..., 1])[..., None]), axis=-1)


def _design(x, u, start, basis):
    # x and u are [batch, lag, channel], ordered newest first.
    n = len(x)
    features = [x.reshape(n, -1), _lift(u, basis).reshape(n, -1), start]
    if basis in ("bilinear", "quadratic"):
        features.append((x[:, 0, :, None]*u[:, 0, None, :]).reshape(n, -1))
    if basis == "quadratic":
        i, j = np.triu_indices(x.shape[2])
        features.append(x[:, 0, i]*x[:, 0, j])
    return np.concatenate(features, axis=1)


def _lags(a, p):
    n, t, d = a.shape
    buf = np.concatenate((np.zeros((n, p-1, d)), a), axis=1)
    return np.stack([buf[:, p-1-j:p-1-j+t] for j in range(p)], axis=2)


def _kernel(z, rows, width):
    distance = (z*z).sum(1)[:, None]+(rows*rows).sum(1)[None, :]-2*(z@rows.T)
    return np.exp(-np.maximum(distance, 0)/(2*width*width))


@dataclass
class _Model:
    spec: tuple
    initial: np.ndarray
    low: np.ndarray
    high: np.ndarray
    center: np.ndarray
    axes: np.ndarray
    w: np.ndarray
    b: np.ndarray
    kernel: tuple | None = None

    def _trajectory(self, u):
        family, p, basis, scale = self.spec
        n, t, _ = u.shape
        if t == 0:
            return np.empty((n, 0, 5))
        if family == "FIR":
            design = _lags(_lift(u, basis), p).reshape(n, t, -1)
            # A fitted offset at each duration carries the free response.
            pred = design@self.w+self.b[np.minimum(np.arange(t), p-1)]
            return np.clip(pred, self.low, self.high)
        state = np.zeros((n, p, self.axes.shape[1]))
        state[:, 0] = (self.initial-self.center)@self.axes
        actions = _lags(u, p)
        boot = np.eye(p-1)
        start = np.zeros((n, p-1))
        output = np.empty((n, t, 5))
        for i in range(t):
            if i < p:
                start[:] = boot[i] if i < p-1 else 0.
            design = _design(state, actions[:, i], start, basis)
            if family == "KARX":
                mu, std, rows, alpha = self.kernel
                z = (design-mu)/std
                estimate = _kernel(z, rows, scale)@alpha + design@self.w+self.b
            else:
                estimate = design@self.w+self.b
            y = np.clip(estimate@self.axes.T+self.center, self.low, self.high)
            output[:, i] = y
            state[:, 1:] = state[:, :-1].copy()
            state[:, 0] = (y-self.center)@self.axes
        return output

    def terminal(self, u):
        u = np.asarray(u, dtype=np.float64)
        if u.shape[1] == 0:
            return np.broadcast_to(self.initial, (len(u), 5)).copy()
        return self._trajectory(u)[:, -1]


class _Fit:
    def __init__(self, reset, u, y):
        self.initial = reset.mean(0)
        obs = np.concatenate((reset, y.reshape(-1, 5)))
        spread = np.maximum(np.ptp(obs, axis=0), .5)
        self.low = obs.min(0)-spread
        self.high = obs.max(0)+spread
        self.center = obs.mean(0)
        _, singular, vectors = np.linalg.svd(obs-self.center, full_matrices=False)
        rank = max(1, int((singular > 1.65*.06*np.sqrt(len(obs))).sum()))
        self.axes = vectors[:rank].T
        self.u = u
        self.y = y
        self.z = (y-self.center)@self.axes
        z0 = np.broadcast_to((self.initial-self.center)@self.axes, self.z[:, :1].shape)
        self.prev = np.concatenate((z0, self.z[:, :-1]), axis=1)

    def fit(self, spec):
        family, p, basis, reg = spec
        n, t = self.u.shape[:2]
        extra = None
        if family == "FIR":
            x = _lags(_lift(self.u, basis), p).reshape(n, t, -1)
            # Eliminate the time indicators before regularizing the lag coefficients.
            x0 = x.mean(0)
            y0 = self.y.mean(0)
            w, _ = _ridge((x-x0).reshape(n*t, -1), (self.y-y0).reshape(n*t, -1), reg)
            b = y0-x0@w
        else:
            lag_z = _lags(self.prev, p).reshape(n*t, p, -1)
            lag_u = _lags(self.u, p).reshape(n*t, p, -1)
            startup = np.tile(np.eye(t, p-1), (n, 1))
            x = _design(lag_z, lag_u, startup, basis)
            target = self.z.reshape(n*t, -1)
            if family == "ARX":
                w, b = _ridge(x, target, reg)
            else:
                w, b = _ridge(x, target, .25)
                mean = x.mean(0)
                std = np.maximum(x.std(0), .18)
                rows = (x-mean)/std
                alpha = np.linalg.solve(_kernel(rows, rows, reg)+.04*np.eye(n*t),
                                        target-(x@w+b))
                extra = (mean, std, rows, alpha)
        return _Model(spec, self.initial, self.low, self.high, self.center, self.axes,
                      w, b, extra)


def _loss(pred, y):
    err = np.abs(pred-y)
    return .65*err.mean()+.35*err[:, -1].mean()


class Agent:
    """All visits share the same model selection rule and a private whole-model bank."""
    def __init__(self, seed: int):
        self.history = []
        self.current = self.local = None

    def update(self, reset, u, y):
        reset, u, y = (np.asarray(a, dtype=np.float64) for a in (reset, u, y))
        assert reset.shape == (4, 5) and u.shape == (12, 8, 2) and y.shape == (12, 8, 5)
        specs = list(_menu())
        loss = np.zeros(len(specs))
        # All time steps of a trajectory remain together. No teacher forcing in validation.
        for fold in range(3):
            held = np.arange(len(u)) % 3 == fold
            train = _Fit(reset, u[~held], y[~held])
            for i, spec in enumerate(specs):
                m = train.fit(spec)
                loss[i] += _loss(m._trajectory(u[held]), y[held])/3.
        best = int(loss.argmin())
        self.local = _Fit(reset, u, y).fit(specs[best])
        prior = [_loss(m._trajectory(u), y) for m in self.history]
        selected = int(np.argmin([*prior, loss[best]]))
        self.history.append(self.local)
        self.current = self.history[selected]
        return dict(candidates=len(specs), local=list(self.local.spec),
                    local_oof=float(loss[best]), prior_min=float(min(prior)) if prior else None,
                    selected=selected, retrieved=selected != len(self.history)-1)

    def predict(self, U):
        return self.current.terminal(U)

    def cold(self, U):
        return self.local.terminal(U)
