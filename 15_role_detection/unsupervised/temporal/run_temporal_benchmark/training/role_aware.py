"""Training della GNN role-aware."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import RoleAwareGNN, build_role_pairs


def train_role(
    train_x, edge_index, edge_attr, architecture: str, positive_mode: str,
    epochs: int, neighbors: int, seed: int,
    min_epochs: int = 20, patience: int = 10,
    ema_alpha: float = 0.2, min_delta: float = 1e-4,
):
    values = train_x.detach().cpu().numpy()
    edge_set = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    pairs = build_role_pairs(values, edge_set, neighbors, positive_mode)
    positive = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    model = RoleAwareGNN(
        train_x.shape[1], 32, 16,
        architecture=architecture,
        edge_dim=edge_attr.shape[1],
    )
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
        z = F.normalize(model(train_x, edge_index, edge_attr), dim=1)
        pos = (z[positive[0]] * z[positive[1]]).sum(1)
        negative = torch.randint(train_x.shape[0], (positive.shape[1],), generator=rng)
        neg = (z[positive[0]] * z[negative]).sum(1)
        role_loss = (1.0 - pos).mean() + F.relu(neg - 0.25).mean()
        negative_edges = torch.stack([
            torch.randint(train_x.shape[0], (edge_index.shape[1],), generator=rng),
            torch.randint(train_x.shape[0], (edge_index.shape[1],), generator=rng),
        ])
        sampled = torch.cat([edge_index, negative_edges], dim=1)
        labels = torch.cat([torch.ones(edge_index.shape[1]), torch.zeros(edge_index.shape[1])])
        link_loss = F.binary_cross_entropy_with_logits(
            (z[sampled[0]] * z[sampled[1]]).sum(1), labels
        )
        loss = role_loss + 0.2 * link_loss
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
