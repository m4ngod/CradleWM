"""Experiment design, diagnostic checks, cost-sensitive learning and time alignment.

Each callback must reset the same simulator before executing either side of
a pair. The assumed endpoint noise scale is 0.35. No hardware is controlled.
"""

from ._api import (
    CLOCKS, diagnose, learn, learn_clock, learn_diagnostic, learn_revised, select_clock,
)

__all__ = [
    "CLOCKS", "diagnose", "learn", "learn_clock", "learn_diagnostic",
    "learn_revised", "select_clock",
]
