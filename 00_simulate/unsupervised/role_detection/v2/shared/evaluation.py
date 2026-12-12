"""Evaluation metrics for the v2 graph autoencoder."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def split_edges(data: Any, seed: int, test_ratio: float = 0.2):
    """Divide archi positivi e negativi mantenendo la semantica della v1."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio deve essere compreso tra 0 e 1")
    generator = torch.Generator(device=data.positive_edges.device)
    generator.manual_seed(seed)
    positive_count = data.positive_edges.shape[1]
    negative_count = data.negative_edges.shape[1]
    test_positive = max(1, int(round(positive_count * test_ratio)))
    test_negative = max(1, int(round(negative_count * test_ratio)))
    positive_order = torch.randperm(positive_count, generator=generator)
    negative_order = torch.randperm(negative_count, generator=generator)
    test_positive_order = positive_order[:test_positive]
    train_positive_order = positive_order[test_positive:]
    test_negative_order = negative_order[:test_negative]
    train_negative_order = negative_order[test_negative:]

    def make_data(pos_order, neg_order):
        return replace(
            data,
            positive_edges=data.positive_edges[:, pos_order],
            negative_edges=data.negative_edges[:, neg_order],
            labels=torch.cat([
                torch.ones(pos_order.numel()),
                torch.zeros(neg_order.numel()),
            ]),
        )

    train_data = make_data(train_positive_order, train_negative_order)
    test_data = make_data(test_positive_order, test_negative_order)
    return train_data, test_data, {
        "test_ratio": test_ratio,
        "train_positive_edges": int(train_positive_order.numel()),
        "test_positive_edges": int(test_positive_order.numel()),
        "train_negative_edges": int(train_negative_order.numel()),
        "test_negative_edges": int(test_negative_order.numel()),
    }


def build_train_edge_graph(data: Any, train_data: Any) -> Any:
    """Mantiene nell'encoder solo gli archi positivi di training e i self-loop."""
    train_pairs = {
        (int(train_data.positive_edges[0, index]), int(train_data.positive_edges[1, index]))
        for index in range(train_data.positive_edges.shape[1])
    }
    keep = []
    for index, (target, source) in enumerate(data.edge_index.t().tolist()):
        if target == source or (source, target) in train_pairs:
            keep.append(index)
    if not keep:
        raise ValueError("il grafo di training non contiene archi utilizzabili")
    indices = torch.tensor(keep, dtype=torch.long, device=data.edge_index.device)
    train_data.edge_index = data.edge_index[:, indices]
    train_data.edge_attr = data.edge_attr[indices]
    return train_data


def evaluate_reconstruction(
    model: Any,
    data: Any,
    embeddings: torch.Tensor | None = None,
) -> dict[str, float]:
    """Valuta ricostruzione su una coppia di archi già campionata."""
    model.eval()
    with torch.no_grad():
        if embeddings is None:
            embeddings = model.encode(data.X, data.edge_index, data.edge_attr)
        pairs = torch.cat([data.positive_edges, data.negative_edges], dim=1)
        logits = model.score(embeddings, pairs)
        loss = F.binary_cross_entropy_with_logits(logits, data.labels)
        predictions = (torch.sigmoid(logits) >= 0.5).float()
        probabilities = torch.sigmoid(logits).cpu().numpy()
        labels_numpy = data.labels.cpu().numpy()
        accuracy = (predictions == data.labels).float().mean()
        positive_score = model.score(embeddings, data.positive_edges).mean()
        negative_score = model.score(embeddings, data.negative_edges).mean()
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc_score(labels_numpy, probabilities)),
        "average_precision": float(
            average_precision_score(labels_numpy, probabilities)
        ),
        "positive_score_mean": float(positive_score),
        "negative_score_mean": float(negative_score),
    }

