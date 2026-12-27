"""Training del MPNN bipartito."""

from __future__ import annotations

import torch
import torch.nn as nn

from role_detection.utils.config import EPOCHS, HIDDEN_DIM, LATENT_DIM, LEARNING_RATE
from .models import BipartiteMPNN


def train_model(data, seed: int = 42, aggregation: str = "mean") -> BipartiteMPNN:
    torch.manual_seed(seed)
    model = BipartiteMPNN(
        data.address_X.shape[1], data.transaction_X.shape[1],
        HIDDEN_DIM, LATENT_DIM, aggregation=aggregation,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        address_embeddings, transaction_embeddings = model.encode(
            data.address_X, data.transaction_X,
            data.address_to_transaction, data.transaction_to_address,
            data.address_to_transaction_attr, data.transaction_to_address_attr,
        )
        pairs = torch.cat([data.positive_pairs, data.negative_pairs], dim=1)
        loss = criterion(model.score(address_embeddings, transaction_embeddings, pairs), data.labels)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            print(f"Epoca {epoch + 1} | Loss: {loss.item():.6f}")
    return model
