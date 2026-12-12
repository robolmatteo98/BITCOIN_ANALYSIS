"""API compatibile per il caricamento dati della role detection v1."""

from .dataset import load_v1_dataset
from .coinbase_filter import apply_coinbase_mode
from .validation import validate_v1_dataset
from .wallet_aggregation import aggregate_wallet_graph_inputs

__all__ = [
    "aggregate_wallet_graph_inputs", "apply_coinbase_mode", "load_v1_dataset",
    "validate_v1_dataset",
]
