"""Training della GNN standard."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import StandardEncoder


def train_standard(
    train_x, edge_index, architecture: str, epochs: int, seed: int,
    min_epochs: int = 20, patience: int = 10,
    ema_alpha: float = 0.2, min_delta: float = 1e-4,
):
    model = StandardEncoder(architecture, train_x.shape[1], 32, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    rng = torch.Generator().manual_seed(seed)
    history = []
    ema_history = []
    ema = None
    best_ema = float("inf")
    stale = 0
    stopped_epoch = epochs
    for epoch in range(epochs):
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
        value = float(loss.detach().cpu())
        history.append(value)
        ema = value if ema is None else ema_alpha * value + (1.0 - ema_alpha) * ema
        ema_history.append(ema)
        if ema < best_ema - min_delta:
            best_ema = ema
            stale = 0
        else:
            stale += 1
        if epoch + 1 >= min_epochs and stale >= patience:
            stopped_epoch = epoch + 1
            break
    model.eval()
    model.training_history = history
    model.training_ema_history = ema_history
    model.stopped_epoch = stopped_epoch
    return model
