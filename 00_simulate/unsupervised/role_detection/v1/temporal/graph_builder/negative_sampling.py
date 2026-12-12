"""Compatibilità: questo componente vive in ``v1.shared``."""

from role_detection.v1.shared.graph_builder.negative_sampling import *  # noqa: F401,F403
from role_detection.v1.shared.graph_builder.negative_sampling import _sample_negative_edges  # noqa: F401

__all__ = ["_sample_negative_edges"]
