"""Compatibilità: questo componente vive in ``v1.shared``."""

from role_detection.v1.shared.graph_builder.scaling import *  # noqa: F401,F403
from role_detection.v1.shared.graph_builder.scaling import _standardize  # noqa: F401

__all__ = ["_standardize"]
