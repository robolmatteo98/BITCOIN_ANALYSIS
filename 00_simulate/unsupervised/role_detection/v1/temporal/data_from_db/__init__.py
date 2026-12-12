"""API compatibile per il caricamento dati della role detection v1."""

from .dataset import (
    load_historical_context,
    load_scoped_features,
    load_v1_dataset,
    load_wallet_manifest,
)
from .wallet_aggregation import aggregate_wallet_graph_inputs
from .wallet_diagnostics import summarize_wallet_graph

__all__ = [
    "aggregate_wallet_graph_inputs", "load_scoped_features",
    "load_historical_context", "load_v1_dataset", "load_wallet_manifest",
    "summarize_wallet_graph",
]
