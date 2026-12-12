"""Metriche della ricostruzione address--transaction."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def encode(model: Any, data: Any):
    return model.encode(
        data.address_X, data.transaction_X,
        data.address_to_transaction, data.transaction_to_address,
        data.address_to_transaction_attr, data.transaction_to_address_attr,
    )


def evaluate_reconstruction(model: Any, data: Any, embeddings=None) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        address_embeddings, transaction_embeddings = embeddings or encode(model, data)
        pairs = torch.cat([data.positive_pairs, data.negative_pairs], dim=1)
        logits = model.score(address_embeddings, transaction_embeddings, pairs)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        labels = data.labels.cpu().numpy()
        predictions = (probabilities >= 0.5).astype(float)
    return {
        "loss": float(F.binary_cross_entropy_with_logits(logits, data.labels)),
        "accuracy": float((predictions == labels).mean()),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
    }
