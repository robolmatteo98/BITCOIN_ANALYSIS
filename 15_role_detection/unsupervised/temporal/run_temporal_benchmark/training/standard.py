"""Training della GNN standard."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import StandardEncoder


def train_standard(train_x, edge_index, architecture: str, epochs: int, seed: int):
    model = StandardEncoder(architecture, train_x.shape[1], 32, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        optimizer.zero_grad()
        z = model(train_x, edge_index)
        count = edge_index.shape[1]
        src = torch.randint(train_x.shape[0], (count,), generator=rng)
        dst = torch.randint(train_x.shape[0], (count,), generator=rng)
        negative = torch.stack([src, dst])
        logits = torch.cat([
            (z[edge_index[0]] * z[edge_index[1]]).sum(1),
            (z[negative[0]] * z[negative[1]]).sum(1),
        ])
        labels = torch.cat([torch.ones(count), torch.zeros(count)])
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
    model.eval()
    return model
