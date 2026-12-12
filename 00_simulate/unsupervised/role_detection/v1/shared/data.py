"""Strutture dati della role detection v1."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GraphData:
    """Grafo e feature pronti per il graph autoencoder."""

    node_names: list[str]
    feature_names: list[str]
    X: torch.Tensor
    P: torch.Tensor
    positive_edges: torch.Tensor
    negative_edges: torch.Tensor
    labels: torch.Tensor
    # Feature trasformate ma non standardizzate, usate per interpretare i ruoli.
    role_features: torch.Tensor
    # Maschera dei nodi che hanno ricevuto almeno un output coinbase.
    coinbase_nodes: torch.Tensor
    # Peso degli archi positivi usato per costruire la propagazione.
    positive_edge_weights: torch.Tensor | None = None
    # Arcs used by an edge-aware encoder, oriented as (target, source).
    edge_index: torch.Tensor | None = None
    edge_attr: torch.Tensor | None = None
    edge_scaler: object | None = None
    role_feature_names: list[str] | None = None

