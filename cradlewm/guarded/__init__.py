"""Adaptive state dimension and an alternative observation-channel safeguard."""
from .growth import Investigation, experiment
from .guard import acquire

__all__ = ["Investigation", "experiment", "acquire"]
