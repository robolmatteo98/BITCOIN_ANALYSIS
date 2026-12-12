"""Compatibilità per le feature derivate condivise tra normal e temporal."""

from role_detection.v1.shared.data_from_db.derived_features import *  # noqa: F401,F403
from role_detection.v1.shared.data_from_db.derived_features import (  # noqa: F401
    _attach_derived_features,
    _read_graph_metrics,
)
