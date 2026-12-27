"""Cluster selection helpers for temporal v2 experiments."""

from __future__ import annotations

from typing import Any

import torch

from kmeans import kmeans_fit, kmeans_predict
from measure_algo import silhouette_score


def assign_to_historical_centroids(
    fit_embeddings: torch.Tensor,
    evaluation_embeddings: torch.Tensor,
    fit_regular: torch.Tensor,
    evaluation_regular: torch.Tensor,
    cluster_count: int,
    evaluation_coinbase_count: int,
) -> tuple[torch.Tensor, float]:
    """Fit centroids on history and assign only the future analysis nodes."""
    # k indica solo i cluster regolari; il gruppo coinbase-like resta separato.
    regular_clusters = cluster_count
    if regular_clusters < 1 or regular_clusters > len(fit_regular):
        raise ValueError(f"k={cluster_count} incompatibile con i nodi storici non coinbase")
    _, centroids = kmeans_fit(
        fit_embeddings[fit_regular], n_clusters=regular_clusters
    )
    assignments = torch.full(
        (len(evaluation_embeddings),), -1, dtype=torch.long,
        device=evaluation_embeddings.device,
    )
    if len(evaluation_regular):
        assignments[evaluation_regular] = kmeans_predict(
            evaluation_embeddings[evaluation_regular], centroids
        )
    score = (
        silhouette_score(
            evaluation_embeddings[evaluation_regular], assignments[evaluation_regular]
        )
        if len(evaluation_regular) > 1
        else 0.0
    )
    return assignments, float(score)


def summarize_cluster_sizes(assignments: torch.Tensor) -> dict[str, int]:
    """Serialize cluster sizes without assuming consecutive cluster IDs."""
    return {
        str(cluster_id): int((assignments == cluster_id).sum())
        for cluster_id in sorted(set(assignments.detach().cpu().tolist()))
    }


def cluster_size_statistics(assignments: torch.Tensor) -> dict[str, float | int]:
    """Return size diagnostics used to reject pathological clusterings."""
    sizes = list(summarize_cluster_sizes(assignments).values())
    total = max(sum(sizes), 1)
    return {
        "min_cluster_size": int(min(sizes, default=0)),
        "min_cluster_fraction": float(min(sizes, default=0) / total),
        "num_clusters": int(len(sizes)),
    }


def select_best_silhouette(
    results: list[dict[str, Any]],
    min_cluster_fraction: float = 0.0,
) -> tuple[dict[str, Any], str]:
    """Select silhouette subject to a minimum cluster-size constraint.

    If no candidate satisfies the constraint, the least pathological candidate
    is retained and the selection mode records that fallback explicitly.
    """
    if not results:
        raise ValueError("la scansione dei cluster non ha prodotto risultati")
    valid = [
        result for result in results
        if result["min_cluster_fraction"] >= min_cluster_fraction
    ]
    candidates = valid or results
    selected = max(
        candidates,
        key=lambda result: result["silhouette_score"]
        if result["silhouette_score"] == result["silhouette_score"]
        else float("-inf"),
    )
    return selected, "silhouette_with_size_constraint" if valid else "size_fallback"
