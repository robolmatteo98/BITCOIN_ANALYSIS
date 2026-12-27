"""Training dei modelli usati dal benchmark temporale."""

from .common import seed_everything
from .models import MINIMAL_FEATURES, RoleAwareGNN, StandardEncoder, build_role_pairs
from .role_aware import train_role
from .standard import train_standard

__all__ = [
    "MINIMAL_FEATURES",
    "RoleAwareGNN",
    "StandardEncoder",
    "build_role_pairs",
    "seed_everything",
    "train_role",
    "train_standard",
]
