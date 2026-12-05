"""GIN e decoder bilineare per il graph autoencoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .GCN_model import BilinearDecoder
from .GraphSAGE_model import _incoming_edges


def _sum_neighbors(
    X: torch.Tensor, source: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Somma le feature dei vicini in ingresso per ogni nodo."""
    aggregated = torch.zeros_like(X)
    aggregated.index_add_(0, target, X[source])
    return aggregated


class GINEncoder(nn.Module):
    """GIN a due layer con epsilon apprendibile."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.epsilon1 = nn.Parameter(torch.zeros(1))
        self.epsilon2 = nn.Parameter(torch.zeros(1))
        self.mlp1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        source, target = _incoming_edges(P)

        aggregated = _sum_neighbors(X, source, target)
        hidden = F.relu(self.mlp1((1 + self.epsilon1) * X + aggregated))

        aggregated = _sum_neighbors(hidden, source, target)
        return self.mlp2((1 + self.epsilon2) * hidden + aggregated)


class GINAutoencoder(nn.Module):
    """Graph autoencoder con encoder GIN e decoder bilineare."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = GINEncoder(input_dim, hidden_dim, latent_dim)
        self.decoder = BilinearDecoder(latent_dim)

    def encode(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return self.encoder(X, P)

    def score(self, Z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.decoder(Z, edge_index)
