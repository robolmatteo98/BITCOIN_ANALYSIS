"""Encoder edge-aware condiviso tra v2 normal e v2 temporal."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from role_detection.utils.gae_autoencoder.GCN_model import BilinearDecoder


def _edge_message(X, edge_index, edge_attr, node_weight, edge_weight):
    target, source = edge_index
    transformed = X @ node_weight
    messages = transformed[source] + edge_attr @ edge_weight
    output = torch.zeros_like(transformed)
    output.index_add_(0, target, messages)
    degree = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
    degree.index_add_(0, target, torch.ones_like(target, dtype=X.dtype))
    return output / degree.clamp_min(1.0).unsqueeze(1)


class EdgeGCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, edge_dim=11):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.1)
        self.E1 = nn.Parameter(torch.randn(edge_dim, hidden_dim) * 0.1)
        self.W2 = nn.Parameter(torch.randn(hidden_dim, latent_dim) * 0.1)
        self.E2 = nn.Parameter(torch.randn(edge_dim, latent_dim) * 0.1)

    def forward(self, X, edge_index, edge_attr):
        hidden = F.relu(_edge_message(X, edge_index, edge_attr, self.W1, self.E1))
        return F.relu(_edge_message(hidden, edge_index, edge_attr, self.W2, self.E2))


class EdgeGATEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, edge_dim=11):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.1)
        self.E1 = nn.Parameter(torch.randn(edge_dim, hidden_dim) * 0.1)
        self.a1 = nn.Parameter(torch.randn(hidden_dim * 2 + edge_dim) * 0.1)
        self.W2 = nn.Parameter(torch.randn(hidden_dim, latent_dim) * 0.1)
        self.E2 = nn.Parameter(torch.randn(edge_dim, latent_dim) * 0.1)
        self.a2 = nn.Parameter(torch.randn(latent_dim * 2 + edge_dim) * 0.1)

    def _layer(self, X, edge_index, edge_attr, W, E, attention):
        target, source = edge_index
        transformed = X @ W
        edge_message = edge_attr @ E
        logits = F.leaky_relu(
            torch.cat([transformed[source], transformed[target], edge_attr], dim=1)
            @ attention,
            negative_slope=0.2,
        )
        max_per_target = torch.full(
            (X.shape[0],), -torch.inf, device=X.device, dtype=X.dtype
        )
        max_per_target.scatter_reduce_(
            0, target, logits, reduce="amax", include_self=True
        )
        weights = torch.exp(logits - max_per_target[target])
        normalizer = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)
        normalizer.scatter_add_(0, target, weights)
        messages = (transformed[source] + edge_message) * (
            weights / normalizer[target].clamp_min(1e-12)
        ).unsqueeze(1)
        output = torch.zeros_like(transformed)
        output.index_add_(0, target, messages)
        return output

    def forward(self, X, edge_index, edge_attr):
        hidden = F.elu(self._layer(X, edge_index, edge_attr, self.W1, self.E1, self.a1))
        return F.elu(self._layer(hidden, edge_index, edge_attr, self.W2, self.E2, self.a2))


class EdgeGraphAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, architecture="gcn", edge_dim=11):
        super().__init__()
        encoder = EdgeGCNEncoder if architecture == "gcn" else EdgeGATEncoder
        self.encoder = encoder(input_dim, hidden_dim, latent_dim, edge_dim)
        self.decoder = BilinearDecoder(latent_dim)

    def encode(self, X, edge_index, edge_attr):
        return self.encoder(X, edge_index, edge_attr)

    def score(self, Z, edge_index):
        return self.decoder(Z, edge_index)
