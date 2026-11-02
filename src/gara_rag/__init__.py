"""Reference implementation of Gain-Aware Retrieval Allocation (GARA)."""

from .allocation import (
    action_curve,
    dynamic_order,
    random_eligible_order,
    static_path_order,
)
from .features import FEATURE_NAMES, features

__all__ = [
    "FEATURE_NAMES",
    "action_curve",
    "dynamic_order",
    "features",
    "random_eligible_order",
    "static_path_order",
]

__version__ = "3.1.0"
