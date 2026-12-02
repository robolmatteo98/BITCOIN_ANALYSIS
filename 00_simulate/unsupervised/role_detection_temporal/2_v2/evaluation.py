"""Evaluation metrics for the v2 graph autoencoder."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def evaluate_reconstruction(model: Any, data: Any) -> dict[str, float]:
    """Evaluate reconstruction on the sampled positive/negative training pairs."""
    model.eval()
    with torch.no_grad():
        embeddings = model.encode(data.X, data.edge_index, data.edge_attr)
        pairs = torch.cat([data.positive_edges, data.negative_edges], dim=1)
        logits = model.score(embeddings, pairs)
        loss = F.binary_cross_entropy_with_logits(logits, data.labels)
        predictions = (torch.sigmoid(logits) >= 0.5).float()
        accuracy = (predictions == data.labels).float().mean()
        positive_score = model.score(embeddings, data.positive_edges).mean()
        negative_score = model.score(embeddings, data.negative_edges).mean()
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "positive_score_mean": float(positive_score),
        "negative_score_mean": float(negative_score),
    }
