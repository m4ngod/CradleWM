'Nested leave-one-pair-out selection. A scalar recurrence is an additional prior.'
import numpy as np
from .agent import diffs, features, fit, pairs, predict


def optimize(contrasts, y, rhos):
    gam = np.array([0.002, 0.01, 0.05, 0.25, 1.25, 6.25])
    lag = rhos[:, None] ** np.arange(39, -1, -1)
    lag /= np.linalg.norm(lag, axis=1, keepdims=True)
    X = np.einsum('rt,ntj->rnj', lag, contrasts)
    g = X @ X.transpose(0, 2, 1)
    inv = np.linalg.inv(g[:, None] + np.eye(len(y)) * gam[None, :, None, None])
    dual = inv @ y
    loo = (dual / np.diagonal(inv, axis1=-1, axis2=-2)) ** 2
    mse = loo.mean(2)
    i, j = np.unravel_index(mse.argmin(), mse.shape)
    b = X[i].T @ dual[i, j] * lag[i, -1]
    return (rhos[i], b, mse[i, j])


def scalar(X, y):
    rho, b, cost = optimize(X, y, np.linspace(-0.98, 0.998, 65))
    return optimize(X, y, np.linspace(max(-0.98, rho - 0.034), min(0.998, rho + 0.034), 41))


def pick(v, y):
    X = diffs(features(v))
    rho, b, _ = scalar(X, y)
    loss = []
    simple = []
    for j in range(len(y)):
        keep = np.arange(len(y)) != j
        t, u, _ = scalar(X[keep], y[keep])
        simple.append((t ** np.arange(39, -1, -1) @ (X[j] @ u) - y[j]) ** 2)
        m = fit(v[keep], y[keep])
        loss.append((predict(m, v[j:j + 1])[0][0] - y[j]) ** 2)
    alt = np.mean(loss)
    cost = np.mean(simple)
    return dict(rho=rho, b=b, scalar_cv=cost, era_cv=alt, small=bool(cost <= alt + 0.5))


def score_one(r, v):
    weights = r['rho'] ** np.arange(39, -1, -1)
    return features(v) @ r['b'] @ weights


def proposals(rng, r):
    v = pairs(rng, 1024)
    dist = np.sqrt(np.mean((v[:, 0] - v[:, 1]) ** 2, 1))
    bank = v[(dist >= 0.35) & (dist <= 0.45)]
    assert len(bank) > 10
    p = score_one(r, bank)
    diff = abs(p[:, 0] - p[:, 1])
    return bank[[diff.argmax(), diff.argmin()]]
