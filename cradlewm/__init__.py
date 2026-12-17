"""CradleWM 1.0.0, active identification of paired dynamics."""
from .competition import Decision, decide
from .learner import CradleWM, Review, fit_candidate, fit_fir

__version__ = "1.0.0"
__all__ = ["CradleWM", "Decision", "Review", "decide", "fit_candidate", "fit_fir"]
