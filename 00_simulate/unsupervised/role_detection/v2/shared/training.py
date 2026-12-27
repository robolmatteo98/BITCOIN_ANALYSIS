"""Training edge-aware condiviso tra v2 normal e v2 temporal."""

from __future__ import annotations

import torch
import torch.nn as nn

from role_detection.utils.config import EPOCHS, HIDDEN_DIM, LATENT_DIM, LEARNING_RATE
from .models import EdgeGraphAutoencoder


def train_model(data, architecture: str = "gcn", mpnn_aggregation: str = "mean",
                mpnn_residual: bool = False, mpnn_gru: bool = False) -> EdgeGraphAutoencoder:
    if architecture not in {"gcn", "gat", "graphsage", "mpnn"}:
        raise ValueError("architettura edge-aware non supportata")
    if data.edge_index is None or data.edge_attr is None:
        raise ValueError("GraphData v2 richiede edge_index ed edge_attr")
    model = EdgeGraphAutoencoder(
        data.X.shape[1], HIDDEN_DIM, LATENT_DIM,
        architecture=architecture, edge_dim=data.edge_attr.shape[1],
        mpnn_aggregation=mpnn_aggregation,
        mpnn_residual=mpnn_residual,
        mpnn_gru=mpnn_gru,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    edge_index = torch.cat([data.positive_edges, data.negative_edges], dim=1)
    training_loss = []
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        embeddings = model.encode(data.X, data.edge_index, data.edge_attr)
        loss = criterion(model.score(embeddings, edge_index), data.labels)
        loss.backward()
        optimizer.step()
        training_loss.append(float(loss.item()))
        if (epoch + 1) % 100 == 0:
            print(f"Epoca {epoch + 1} | Loss: {loss.item():.6f}")
    model.training_loss = training_loss
    return model
