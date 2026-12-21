"""Frozen 11-B cold comparisons plus the Stage 10 native sequential review.

The inputs are shared, ordered histories. No 192-history bank, source edit,
task identity, test data or simulator is required. Match the observation budget
only. Search effort and prior data differ. HOUDINI is the finite NumPy adaptation.
Run in a fresh process with the BLAS thread limits set before importing NumPy.
"""
from pathlib import Path
import sys

import numpy as np


_root = Path(__file__).resolve().parent.parent
BASE = _root / "release13/public/research/stage11"
if not BASE.is_dir():
    BASE = _root / "stage11"  # sibling directories in the published research tree
if not (BASE / "incumbent/__init__.py").is_file():
    raise ImportError(f"Missing the public Stage 11 package at {BASE}")

# These modules use top-level imports. Fail loudly on another checkout or
# unrelated module with the same name. Neither run.py nor follow.study is imported.
_saved = sys.path[:]
try:
    sys.path.insert(0, str(BASE))
    import incumbent
    import invent
    import houdini
finally:
    sys.path[:] = _saved

for _name in ("incumbent", "invent", "houdini", "runtime", "learner", "model",
              "growth", "synthesis", "engine", "operators", "integrated", "rival"):
    _module = sys.modules[_name]
    if not Path(_module.__file__).resolve().is_relative_to(BASE):
        raise ImportError(f"Expected {_name} under {BASE}, got {_module.__file__}")


def _array(value, shape):
    a = np.array(value, dtype=float, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite array of shape {shape}")
    return a


def _zero(x):
    return np.zeros(len(x))


def prepare(x, y, rx, *, prior=None):
    """Commit all forecasts, then accept a single vector of 16 review labels."""
    x = _array(x, (48, 8, 3))
    y = _array(y, (48,))
    rx = _array(rx, (16, 8, 3))
    histories = np.concatenate((x, rx)).reshape(64, -1)
    if np.abs(histories).max() > 1 or len(np.unique(histories, axis=0)) != 64:
        raise ValueError("Expected 64 distinct histories in [-1,1]")

    if prior is None:
        prior = incumbent.fit(x, y)
    native = prior.stage(rx)
    graph, info = invent.train(x, y, prior)
    serial = invent.search(x, y, True)
    prefix = invent.search(x[:36], y[:36], True)
    error = invent.error(prefix.predict, x[36:], y[36:])
    auto = graph if info["forecast_error"] < error else serial
    methods = dict(old=prior.full, serial=serial.predict, auto=auto.predict,
                   houdini=houdini.fit(x, y).predict, kernel=prior.kernel)
    pending = {k: _array(fn(rx), (16,)) for k, fn in methods.items()}
    used = False

    def decide(ry):
        nonlocal used
        if used:
            raise RuntimeError("Review already consumed")
        used = True
        ry = _array(ry, (16,))
        accepted = incumbent.duel(pending["old"], np.zeros(16), ry)
        base = prior.full if accepted else _zero
        baseline = pending["old"] if accepted else np.zeros(16)
        deployed = {k: fn if incumbent.duel(pending[k], baseline, ry) else base
                    for k, fn in methods.items()}
        # Stage 10 allows sequential replacements on the same 16 observations.
        # This differs from 11-B's one-off incumbent, reported separately as old.
        deployed["full10"] = native(ry)["full"]
        return deployed

    return decide
