"""Valutazione della ricostruzione delle relazioni nella role detection v1."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from .graph_builder.propagation import _build_propagation_matrix


def split_edges(
    data: Any,
    seed: int,
    test_ratio: float = 0.2,
) -> tuple[Any, Any, dict[str, int | float]]:
    """Divide archi positivi e negativi in training e test."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio deve essere compreso tra 0 e 1")

    generator = torch.Generator(device=data.positive_edges.device)
    generator.manual_seed(seed)

    positive_count = data.positive_edges.shape[1]
    negative_count = data.negative_edges.shape[1]
    test_positive_count = max(1, int(round(positive_count * test_ratio)))
    test_negative_count = max(1, int(round(negative_count * test_ratio)))

    positive_order = torch.randperm(positive_count, generator=generator)
    negative_order = torch.randperm(negative_count, generator=generator)

    test_positive_order = positive_order[:test_positive_count]
    train_positive_order = positive_order[test_positive_count:]
    test_negative_order = negative_order[:test_negative_count]
    train_negative_order = negative_order[test_negative_count:]

    train_data = replace(
        data,
        positive_edges=data.positive_edges[:, train_positive_order],
        negative_edges=data.negative_edges[:, train_negative_order],
        labels=torch.cat([
            torch.ones(train_positive_order.numel()),
            torch.zeros(train_negative_order.numel()),
        ]),
    )
    test_data = replace(
        data,
        positive_edges=data.positive_edges[:, test_positive_order],
        negative_edges=data.negative_edges[:, test_negative_order],
        labels=torch.cat([
            torch.ones(test_positive_order.numel()),
            torch.zeros(test_negative_order.numel()),
        ]),
    )
    split_info = {
        "test_ratio": test_ratio,
        "train_positive_edges": int(train_positive_order.numel()),
        "test_positive_edges": int(test_positive_order.numel()),
        "train_negative_edges": int(train_negative_order.numel()),
        "test_negative_edges": int(test_negative_order.numel()),
    }
    return train_data, test_data, split_info


def build_train_graph(data: Any, train_data: Any) -> Any:
    """Ricostruisce la propagazione usando solo gli archi di training."""
    weights = data.positive_edge_weights
    if weights is None:
        weights = torch.ones(data.positive_edges.shape[1], dtype=torch.float32)

    edge_pairs = {
        (int(data.positive_edges[0, index]), int(data.positive_edges[1, index])): float(weights[index])
        for index in range(data.positive_edges.shape[1])
    }
    train_pairs = [
        (int(train_data.positive_edges[0, index]), int(train_data.positive_edges[1, index]))
        for index in range(train_data.positive_edges.shape[1])
    ]
    train_weights = {pair: edge_pairs[pair] for pair in train_pairs}
    train_propagation = _build_propagation_matrix(
        train_weights,
        len(data.node_names),
        "sparse" if data.P.is_sparse else "dense",
    )
    train_data.P = train_propagation
    return train_data


def evaluate_link_prediction(model: Any, embeddings: torch.Tensor, graph: Any) -> dict[str, float]:
    """Calcola metriche di ricostruzione su un insieme di archi."""
    edge_index = torch.cat([graph.positive_edges, graph.negative_edges], dim=1)
    labels = torch.cat([
        torch.ones(graph.positive_edges.shape[1]),
        torch.zeros(graph.negative_edges.shape[1]),
    ])
    with torch.no_grad():
        logits = model.score(embeddings, edge_index)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        predictions = (probabilities >= 0.5).astype(float)
        labels_numpy = labels.cpu().numpy()

    return {
        "loss": float(F.binary_cross_entropy_with_logits(logits, labels).item()),
        "accuracy": float((predictions == labels_numpy).mean()),
        "roc_auc": float(roc_auc_score(labels_numpy, probabilities)),
        "average_precision": float(
            average_precision_score(labels_numpy, probabilities)
        ),
    }

