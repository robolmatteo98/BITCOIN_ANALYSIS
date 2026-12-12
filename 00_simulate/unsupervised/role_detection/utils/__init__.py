"""Utility condivise dalle pipeline di role detection."""

from .historical_context import (
    HISTORICAL_CONTEXT_FEATURES,
    attach_historical_context,
    build_historical_context,
)

__all__ = [
    "HISTORICAL_CONTEXT_FEATURES",
    "attach_historical_context",
    "build_historical_context",
]
