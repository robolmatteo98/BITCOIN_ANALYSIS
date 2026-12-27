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


class EdgeGraphSAGEEncoder(nn.Module):
    """GraphSAGE edge-aware con aggregazione mean e concatenazione self/neighbors."""

    def __init__(self, input_dim, hidden_dim, latent_dim, edge_dim=11):
        super().__init__()
        self.self1 = nn.Linear(input_dim, hidden_dim)
        self.neighbor1 = nn.Linear(input_dim, hidden_dim, bias=False)
        self.edge1 = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.out1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.self2 = nn.Linear(hidden_dim, latent_dim)
        self.neighbor2 = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.edge2 = nn.Linear(edge_dim, latent_dim, bias=False)
        self.out2 = nn.Linear(latent_dim * 2, latent_dim)

    @staticmethod
    def _layer(X, edge_index, edge_attr, self_layer, neighbor_layer, edge_layer, out_layer):
        target, source = edge_index
        messages = neighbor_layer(X[source]) + edge_layer(edge_attr)
        aggregated = torch.zeros(
            (X.shape[0], messages.shape[1]), dtype=X.dtype, device=X.device
        )
        aggregated.index_add_(0, target, messages)
        degree = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
        degree.index_add_(0, target, torch.ones_like(target, dtype=X.dtype))
        aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(1)
        return F.relu(out_layer(torch.cat([self_layer(X), aggregated], dim=1)))

    def forward(self, X, edge_index, edge_attr):
        hidden = self._layer(
            X, edge_index, edge_attr,
            self.self1, self.neighbor1, self.edge1, self.out1,
        )
        return self._layer(
            hidden, edge_index, edge_attr,
            self.self2, self.neighbor2, self.edge2, self.out2,
        )


class EdgeMPNNLayer(nn.Module):
    """Message-passing layer with explicit node-pair and edge messages."""

    def __init__(self, input_dim, output_dim, edge_dim, aggregation="mean", residual=False, gru=False):
        super().__init__()
        if aggregation not in {"sum", "mean", "attention"}:
            raise ValueError("aggregation deve essere sum, mean oppure attention")
        self.aggregation = aggregation
        self.residual_enabled = residual
        self.gru_enabled = gru
        self.message = nn.Sequential(
            nn.Linear(input_dim * 2 + edge_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(input_dim + output_dim, output_dim),
            nn.ReLU(),
        )
        self.residual = (
            nn.Linear(input_dim, output_dim) if residual else None
        )
        self.attention = (
            nn.Sequential(
                nn.Linear(input_dim * 2 + edge_dim, output_dim),
                nn.LeakyReLU(0.2),
                nn.Linear(output_dim, 1),
            ) if aggregation == "attention" else None
        )
        self.gru = nn.GRUCell(output_dim, output_dim) if gru else None

    def forward(self, X, edge_index, edge_attr):
        target, source = edge_index
        pair_input = torch.cat([X[target], X[source], edge_attr], dim=1)
        messages = self.message(pair_input)
        if self.aggregation == "attention":
            logits = self.attention(pair_input).squeeze(1)
            max_per_target = torch.full(
                (X.shape[0],), -torch.inf, dtype=X.dtype, device=X.device
            )
            max_per_target.scatter_reduce_(
                0, target, logits, reduce="amax", include_self=True
            )
            weights = torch.exp(logits - max_per_target[target])
            normalizer = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
            normalizer.scatter_add_(0, target, weights)
            messages = messages * (
                weights / normalizer[target].clamp_min(1e-12)
            ).unsqueeze(1)
        aggregated = torch.zeros(
            (X.shape[0], messages.shape[1]), dtype=X.dtype, device=X.device
        )
        aggregated.index_add_(0, target, messages)
        if self.aggregation == "mean":
            degree = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
            degree.index_add_(0, target, torch.ones_like(target, dtype=X.dtype))
            aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(1)
        updated = self.update(torch.cat([X, aggregated], dim=1))
        residual_state = self.residual(X) if self.residual is not None else torch.zeros_like(updated)
        if self.residual_enabled:
            updated = updated + residual_state
        if self.gru is not None:
            updated = self.gru(updated, residual_state)
        return updated


class EdgeMPNNEncoder(nn.Module):
    """Two-layer MPNN: m_ij = MLP(h_i, h_j, e_ij)."""

    def __init__(self, input_dim, hidden_dim, latent_dim, edge_dim=11,
                 aggregation="mean", residual=False, gru=False):
        super().__init__()
        self.layer1 = EdgeMPNNLayer(
            input_dim, hidden_dim, edge_dim, aggregation, residual, gru
        )
        self.layer2 = EdgeMPNNLayer(
            hidden_dim, latent_dim, edge_dim, aggregation, residual, gru
        )

    def forward(self, X, edge_index, edge_attr):
        hidden = self.layer1(X, edge_index, edge_attr)
        return self.layer2(hidden, edge_index, edge_attr)


class EdgeGraphAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, architecture="gcn", edge_dim=11,
                 mpnn_aggregation="mean", mpnn_residual=False, mpnn_gru=False):
        super().__init__()
        encoders = {
            "gcn": EdgeGCNEncoder,
            "gat": EdgeGATEncoder,
            "graphsage": EdgeGraphSAGEEncoder,
            "mpnn": EdgeMPNNEncoder,
        }
        if architecture not in encoders:
            raise ValueError(f"architettura edge-aware non supportata: {architecture}")
        encoder = encoders[architecture]
        if architecture == "mpnn":
            self.encoder = encoder(
                input_dim, hidden_dim, latent_dim, edge_dim,
                aggregation=mpnn_aggregation,
                residual=mpnn_residual,
                gru=mpnn_gru,
            )
        else:
            self.encoder = encoder(input_dim, hidden_dim, latent_dim, edge_dim)
        self.decoder = BilinearDecoder(latent_dim)

    def encode(self, X, edge_index, edge_attr):
        return self.encoder(X, edge_index, edge_attr)

    def score(self, Z, edge_index):
        return self.decoder(Z, edge_index)
