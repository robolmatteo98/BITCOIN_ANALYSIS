"""GraphSAGE e decoder bilineare per il graph autoencoder.

L'implementazione usa ``data.P`` già costruita dalla pipeline. Gli archi sono
letti come ``P[destinazione, sorgente]`` e l'aggregatore è la media dei vicini
in ingresso. Il nodo corrente viene concatenato separatamente alla media.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .GCN_model import BilinearDecoder


def _incoming_edges(P: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Restituisce ``(source, target)`` dagli archi codificati in ``P``."""
    if P.is_sparse:
        indices = P.coalesce().indices()
        target, source = indices[0], indices[1]
    else:
        target, source = (P > 0).nonzero(as_tuple=True)

    # Il self-loop non partecipa all'aggregazione: la feature del nodo viene
    # inserita esplicitamente dall'operatore GraphSAGE.
    keep = source != target
    return source[keep], target[keep]


def _mean_neighbors(
    X: torch.Tensor, source: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Calcola la media delle feature dei vicini per ogni nodo."""
    aggregated = torch.zeros_like(X)
    aggregated.index_add_(0, target, X[source])

    degree = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
    degree.index_add_(0, target, torch.ones_like(target, dtype=X.dtype))
    return aggregated / degree.clamp_min(1).unsqueeze(1)


class GraphSAGEEncoder(nn.Module):
    """GraphSAGE mean aggregator a due layer."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim * 2, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim * 2, latent_dim)

    def forward(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        source, target = _incoming_edges(P)

        neighbors = _mean_neighbors(X, source, target)
        hidden = F.relu(self.layer1(torch.cat([X, neighbors], dim=1)))

        neighbors = _mean_neighbors(hidden, source, target)
        return self.layer2(torch.cat([hidden, neighbors], dim=1))


class GraphSAGEAutoencoder(nn.Module):
    """Graph autoencoder con encoder GraphSAGE e decoder bilineare."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = GraphSAGEEncoder(input_dim, hidden_dim, latent_dim)
        self.decoder = BilinearDecoder(latent_dim)

    def encode(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        return self.encoder(X, P)

    def score(self, Z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.decoder(Z, edge_index)
