"""API compatibile per il caricamento dati della role detection v1."""

from .dataset import load_v1_dataset
from .wallet_aggregation import aggregate_wallet_graph_inputs

__all__ = [
    "aggregate_wallet_graph_inputs", "load_v1_dataset",
]
