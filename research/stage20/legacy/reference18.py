"""Classical system identification on the actually acquired trajectory prefix.

Use one Reference per stream and policy. At 12 traces use the unmodified
sysid16 learner, including its own whole-model archive. At 2 to 11 use the
same 44 proposals and at most three whole-trajectory validation folds. With
one trace only, prefer the smallest linear autoregression at the stronger
of its two ridge settings. Its calibration score is chronological.
"""
from __future__ import annotations

import numpy as np
import sysid16 as classic


ONE = ("ARX", 1, "linear", 1.25)


def _suffix_score(model, u, y, cut):
    # Simulate from reset, without injecting measured intermediate states.
    return float(classic._loss(model._trajectory(u)[:, cut:], y[:, cut:]))


class Reference(classic.Agent):
    """Archive all locally fitted models. predict and cold never change it."""

    def __init__(self):
        super().__init__(0)

    def update(self, reset, u, y):
        reset, u, y = (np.asarray(a, dtype=np.float64) for a in (reset, u, y))
        n = len(u)
        if not (1 <= n <= 12 and reset.shape == (4, 5)
                and u.shape == (n, 8, 2) and y.shape == (n, 8, 5)):
            raise ValueError("Need four resets and 1 to 12 complete eight-step traces")
        if not all(np.isfinite(v).all() for v in (reset, u, y)):
            raise ValueError("Non-finite observation or command")
        if n == 12:
            return super().update(reset, u, y)

        if n == 1:
            # Eight transitions for up to seven regressors plus an intercept.
            # A fixed positive ridge avoids trying to rank 44 fits on one path.
            specs = [ONE]
            cuts = (4, 6)
            loss = np.zeros(1)
            prior = np.zeros(len(self.history))
            for cut in cuts:
                model = classic._Fit(reset, u[:, :cut], y[:, :cut]).fit(ONE)
                loss[0] += _suffix_score(model, u, y, cut) / len(cuts)
                for i, old in enumerate(self.history):
                    prior[i] += _suffix_score(old, u, y, cut) / len(cuts)
        else:
            specs = list(classic._menu())
            loss = np.zeros(len(specs))
            folds = min(n, 3)
            for fold in range(folds):
                held = np.arange(n) % folds == fold
                train = classic._Fit(reset, u[~held], y[~held])
                # Weight every trajectory equally even for uneven folds.
                weight = held.sum() / n
                for i, spec in enumerate(specs):
                    pred = train.fit(spec)._trajectory(u[held])
                    loss[i] += weight * classic._loss(pred, y[held])
            prior = np.array([classic._loss(m._trajectory(u), y) for m in self.history])

        if not (np.isfinite(loss).all() and np.isfinite(prior).all()):
            raise FloatingPointError("Non-finite system identification score")
        best = int(loss.argmin())
        self.local = classic._Fit(reset, u, y).fit(specs[best])
        selected = int(np.argmin([*prior, loss[best]]))
        self.history.append(self.local)
        self.current = self.history[selected]
        return dict(candidates=len(specs), local=list(self.local.spec),
                    local_oof=float(loss[best]), prior_min=float(min(prior)) if len(prior) else None,
                    selected=selected, retrieved=selected != len(self.history)-1)
