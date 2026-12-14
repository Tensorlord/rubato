"""Separate, preparation-only longer-history TRAIN intake.

This package never fits a model or admits prepared data to an optimizer.
"""

from .profile import IntakeError, Profile, digest, load_profile
from .frontend import HistoryStream, eligible_ends, history_is_clear, negative_eligible_ends, validate_head

__all__ = [
    "IntakeError", "Profile", "digest", "load_profile", "HistoryStream",
    "eligible_ends", "history_is_clear", "negative_eligible_ends", "validate_head",
]
