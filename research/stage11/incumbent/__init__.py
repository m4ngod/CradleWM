"""Training-only selections and optional native review for frozen CWM stage 10.

See README.md. No simulator, evaluation labels, mechanism descriptor or task ID.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

_LEGACY = Path(__file__).resolve().parents[1] / "legacy"
_path = sys.path[:]
try:
    sys.path.insert(0, str(_LEGACY))
    import runtime as _rt
    import integrated as _combined
    import growth as _local
    import rival as _gp
    # Refuse a stale import from another checkout.
    for mod in (_rt, _combined, _local, _gp):
        if Path(mod.__file__).resolve().parent != _LEGACY:
            raise ImportError(f"Expected module {mod.__name__} under {_LEGACY}")
finally:
    sys.path[:] = _path

duel = _rt.duel


def _arr(x, shape):
    a = np.array(x, dtype=float, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite array with shape {shape}")
    return a


def acquire(pool, measure):
    """Ask a one-index callback for 48 distinct labels, 8 initial probes."""
    x = _arr(pool, (192, 8, 3))
    seen = []

    def ask(i):
        i = int(i)
        if not 0 <= i < len(x) or i in seen or len(seen) >= 48:
            raise ValueError("Invalid or repeated query")
        seen.append(i)
        value = float(measure(i))
        if not np.isfinite(value):
            raise ValueError("Non-finite measurement")
        return value

    ids, y = _rt.acquire(x, ask, 48)
    if ids != seen or len(ids) != 48:
        raise RuntimeError("Query log mismatch")
    return ids, y


def _extensions(x, y):
    curve = _local.pick(_local.trace(x), y)["grow"]
    options, _, risks = _combined.propose(x, y)
    route = min(risks, key=risks.get)
    return {"curve": curve, "projection": options[route]}, route, risks


def _errors(models, x, y):
    return {k: float(np.mean((f(x) - y)**2)**.5) for k, f in models.items()}


@dataclass
class Fit:
    program: object
    full: object
    kernel: object
    info: dict
    _models: dict

    @property
    def alarm(self):
        return self.info["alarm"]

    def predict(self, x):
        return self.full(x)

    def stage(self, review_x):
        """Prepare all original forecasts before the one review vector arrives.

        Returned callable accepts only a length-16 measurement vector. Its choices
        reproduce the original sequential review, for a separate diagnostic.
        """
        rx = _arr(review_x, (16, 8, 3))
        models = dict(self._models, kernel=self.kernel)
        pending = {k: f(rx) for k, f in models.items()}

        def reveal(review_y):
            y = _arr(review_y, (16,))

            def compete(k, current):
                if k in pending and duel(pending[k], pending[current], y):
                    return k
                return current

            program = "keep"
            # Stage 8 ordered duels, followed by expression and composition.
            for k in models:
                if k not in ("keep", "curve", "projection", "kernel"):
                    program = compete(k, program)
            curve = compete("curve", program)
            full = compete("projection", curve)
            kernel = compete("kernel", program)
            return dict(program=models[program], full=models[full], kernel=models[kernel],
                        curve=models[curve], keys=dict(program=program, full=full,
                                                      kernel=kernel, curve=curve))
        return reveal

    def native(self, rx, ry):
        return self.stage(rx)(ry)


def fit(X, y, *, pool=None, ids=None):
    """Fit three one-shot candidates using only the ordered 48 fitting labels.

    Supplying the unlabelled 192-bank plus indices exactly preserves the old
    sparse-event thresholds. Omitting both estimates those thresholds from X.
    """
    x = _arr(X, (48, 8, 3))
    y = _arr(y, (48,))
    if (pool is None) != (ids is None):
        raise ValueError("Supply pool and ids together")
    bank = pool is not None
    if not bank:
        pool, ids = x, list(range(48))
    else:
        pool = _arr(pool, (192, 8, 3))
        ii = np.asarray(ids)
        if (ii.shape != (48,) or ii.dtype.kind not in "iu" or len(set(ii)) != 48
                or ii.min() < 0 or ii.max() >= 192 or not np.array_equal(pool[ii], x)):
            raise ValueError("Invalid bank indices or X does not match pool[ids]")
        ids = ii.tolist()
    # Reuse exactly the screen of runtime.check_prefix. Its ordered errors
    # also provide training-only scores for the common single-review protocol.
    prior, added = _rt.legacy(pool, ids[:36], y[:36])
    err = _errors(dict(keep=_rt.zero, **prior, **added), x[36:], y[36:])
    diagnostic = min(err, key=err.get)
    rmse = err[diagnostic]
    threshold = float(max(1.75 * _rt.SD, .15 * np.linalg.norm(y[36:]) / np.sqrt(12)))
    trigger = bool(rmse > threshold)
    base, extra = _rt.legacy(pool, ids, y)
    models = dict(keep=_rt.zero, **base, **extra)
    # A prefix branch may be absent after the refit. Never impute an error.
    program = min((k for k in models if k in err), key=err.get)
    info = dict(alarm=trigger, diagnostic=diagnostic, rmse=rmse, threshold=threshold,
                program=program, pool_size=len(pool), prefix_rmse=err)
    if trigger:
        partial, first_route, _ = _extensions(x[:36], y[:36])
        err.update(_errors(partial, x[36:], y[36:]))
        edits, route, risks = _extensions(x, y)
        models.update(edits)
        info.update(prefix_route=first_route, route=route, risks=risks)
    full = min((k for k in models if k in err), key=err.get)
    info["full"] = full
    return Fit(models[program], models[full], _gp.fit(x, y), info, models)
