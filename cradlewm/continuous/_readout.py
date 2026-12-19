"""Integrate over representation, response scale and common measurement drift."""
import numpy as np

from ._kernels import CONTINUOUS, EXTENDED, N_PAIRS, N_SUPPORT, matrices

_GROUPS = {
    "bounded": EXTENDED,
    "continuous": CONTINUOUS,
    "omit_clip": tuple(g for g in EXTENDED if g != "clip"),
    "omit_accumulator": tuple(g for g in EXTENDED if g != "accumulator"),
    "omit_oscillator": tuple(g for g in EXTENDED if g != "oscillator"),
    "new_only": EXTENDED[3:],
    "difference_only": CONTINUOUS,
    "always_levels": CONTINUOUS,
    "short": ("short",),
    "additive": ("short", "full"),
    "waveform_gp": ("waveform",),
}
METHODS = tuple(_GROUPS)
_NOISE_MM = 0.35
_DRIFT_MM = np.array([0.0, 0.35, 1.0, 3.0, 10.0, 30.0, 100.0])
_VARIANCES = np.r_[0.0, 0.12 * 2.0 ** np.arange(10)] ** 2


def _transform():
    """Eight orthonormal contrasts and seven centered pair sums."""
    differences = np.kron(np.eye(N_PAIRS), [[1.0, -1.0]]) / np.sqrt(2.0)
    helmert = np.zeros((N_PAIRS - 1, N_PAIRS))
    for j in range(1, N_PAIRS):
        helmert[j - 1, :j] = 1.0
        helmert[j - 1, j] = -j
        helmert[j - 1] /= np.sqrt(j * (j + 1))
    return np.vstack([differences, np.kron(helmert, [[1.0, 1.0]]) / np.sqrt(2.0)])


_TRANSFORM = _transform()


def _posterior(kernel, cross, y, drift, log_prior):
    """Average predictions under the discrete Gaussian observation model.

    Axes are drift, candidate representation, response variance, and mode.
    The projected means have extra noise from their pair-common offset.
    """
    sd = np.full((len(drift), len(y)), _NOISE_MM)
    sd[:, N_PAIRS:] = np.hypot(_NOISE_MM, np.sqrt(2.0) * drift[:, None])
    whitened = kernel[None] / sd[:, None, :, None] / sd[:, None, None, :]
    eigenvalues, basis = np.linalg.eigh(whitened)
    rhs = y[None, None, :, None] / sd[:, None, :, None]
    target = (basis.swapaxes(-2, -1) @ rhs)[..., 0]
    variance = _VARIANCES[None, None, :, None]
    diagonal = 1.0 + np.maximum(eigenvalues[:, :, None, :], 0.0) * variance
    terms = np.log(diagonal) + target[:, :, None, :] ** 2 / diagonal
    likelihood = -np.log(sd).sum(axis=1)[:, None, None] - 0.5 * terms.sum(axis=-1)
    evidence = np.logaddexp.reduce(likelihood, axis=2)
    probability = np.exp(likelihood - evidence[..., None])
    shrink = (probability[..., None] * variance / diagonal).sum(axis=-2)
    alpha = (basis @ (target * shrink)[..., None]) / sd[:, None, :, None]
    forecasts = (cross[None] @ alpha)[..., 0]
    evidence += log_prior[None, :]
    weights = np.exp(evidence - evidence.max())
    weights /= weights.sum()
    return (weights[:, :, None] * forecasts).sum(axis=(0, 1))


def _pairs(data, count=None):
    paths = np.asarray(data, dtype=float)
    if paths.ndim != 3 or paths.shape[1:] != (2, 41) or not len(paths):
        raise ValueError("expected a nonempty array of shape (n, 2, 41)")
    if count is not None and len(paths) != count:
        raise ValueError(f"expected {count} pairs")
    if not np.isfinite(paths).all():
        raise ValueError("paths must be finite")
    return paths


def predict(support, readings, queries, *, method="bounded"):
    """Return left-minus-right endpoint forecasts in mm for (Q, 2, 41) paths.

    Arguments are eight support pairs of speed histories with shape (8, 2, 41),
    their scalar sensor readings with shape (8, 2) in mm, and the query pairs.
    This low-level estimator does not acquire data or run the adoption test.
    Use learn for a complete encounter with matched release checks.

    The continuous reader uses the original three representation groups.
    The bounded reader adds clipping, damped accumulators and oscillators.
    The omit_* and new_only ablations act on the bounded bank. The other
    ablations compare with the continuous reader. See METHODS for names.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    support = _pairs(support, N_PAIRS)
    queries = _pairs(queries)
    readings = np.asarray(readings, dtype=float)
    if readings.shape != (N_PAIRS, 2) or not np.isfinite(readings).all():
        raise ValueError("expected finite paired readings of shape (8, 2)")

    # Normalization is always based on the first eight difference modes.
    gram, prior = matrices(support, queries, _GROUPS[method])
    transform = _TRANSFORM[:N_PAIRS] if method == "difference_only" else _TRANSFORM
    kernel = transform @ gram[:, :N_SUPPORT] @ transform.T
    cross = (gram[:, N_SUPPORT::2] - gram[:, N_SUPPORT + 1::2]) @ transform.T
    scale = kernel[:, :N_PAIRS, :N_PAIRS].diagonal(axis1=1, axis2=2).mean(axis=1)
    scale = np.maximum(1e-10, scale)[:, None, None]
    drift = _DRIFT_MM[:1] if method in ("difference_only", "always_levels") else _DRIFT_MM
    result = _posterior(kernel / scale, cross / scale, transform @ readings.ravel(), drift, prior)
    if not np.isfinite(result).all():
        raise FloatingPointError("non-finite prediction")
    return result

