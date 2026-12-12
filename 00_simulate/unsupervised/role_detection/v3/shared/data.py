"""Struttura dati del grafo bipartito address--transaction."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class BipartiteGraphData:
    address_names: list[str]
    transaction_names: list[str]
    address_feature_names: list[str]
    transaction_feature_names: list[str]
    address_X: torch.Tensor
    transaction_X: torch.Tensor
    address_to_transaction: torch.Tensor
    transaction_to_address: torch.Tensor
    address_to_transaction_attr: torch.Tensor
    transaction_to_address_attr: torch.Tensor
    positive_pairs: torch.Tensor
    negative_pairs: torch.Tensor
    labels: torch.Tensor
    coinbase_addresses: torch.Tensor
    role_features: torch.Tensor
    role_feature_names: list[str]

    @property
    def node_names(self) -> list[str]:
        """Alias compatibile con le funzioni di analisi dei cluster v1/v2."""
        return self.address_names

    @property
    def feature_names(self) -> list[str]:
        return self.address_feature_names
