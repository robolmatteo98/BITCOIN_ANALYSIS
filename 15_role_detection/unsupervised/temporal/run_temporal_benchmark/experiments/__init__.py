"""Esperimenti eseguiti dal benchmark temporale."""

from .role_aware import run_role_aware_gnn
from .standard import run_standard_gnn
from .structural import run_structural

__all__ = ["run_role_aware_gnn", "run_standard_gnn", "run_structural"]
