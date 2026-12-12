"""Compatibilità: questo componente vive in ``v1.shared``."""

from role_detection.v1.shared.graph_builder.propagation import *  # noqa: F401,F403
from role_detection.v1.shared.graph_builder.propagation import _build_propagation_matrix  # noqa: F401

__all__ = ["_build_propagation_matrix"]
