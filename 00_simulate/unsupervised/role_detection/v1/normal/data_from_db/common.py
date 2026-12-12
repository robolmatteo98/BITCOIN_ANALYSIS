"""Compatibilità: la configurazione DB comune vive in ``v1.shared``."""

from role_detection.v1.shared.data_from_db.common import *  # noqa: F401,F403
from role_detection.v1.shared.data_from_db.common import _database_connection  # noqa: F401
