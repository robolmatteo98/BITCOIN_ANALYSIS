"""Cluster selection helpers for temporal v2 experiments."""

from __future__ import annotations

from typing import Any

import torch
from sklearn.mixture import GaussianMixture

from kmeans import kmeans_fit, kmeans_predict
from .cluster_metrics import clustering_quality


def assign_to_fit_centroids(
    fit_embeddings: torch.Tensor,
    evaluation_embeddings: torch.Tensor,
    fit_regular: torch.Tensor,
    evaluation_regular: torch.Tensor,
    cluster_count: int,
    seed: int = 42,
    silhouette_sample_size: int | None = 2048,
    cluster_method: str = "kmeans",
    gmm_covariance_type: str = "full",
    gmm_reg_covar: float = 1e-6,
) -> tuple[torch.Tensor, dict, dict, dict[str, int], torch.Tensor | None]:
    """Fit centroids on fit data and assign evaluation nodes.

    The fit silhouette is returned for model selection.  The evaluation
    silhouette is returned only as a post-fit diagnostic and must not be used
    to choose ``k``.
    """
    # ``cluster_count`` indica esclusivamente i cluster regolari. Gli eventuali
    # nodi coinbase-like restano nel gruppo speciale -1 e non entrano in k.
    regular_clusters = cluster_count
    if regular_clusters < 1 or regular_clusters > len(fit_regular):
        raise ValueError(f"k={cluster_count} incompatibile con i nodi del fit non coinbase")
    fit_points = fit_embeddings[fit_regular]
    if cluster_method == "kmeans":
        fit_assignments, centroids = kmeans_fit(
            fit_points, n_clusters=regular_clusters, seed=seed
        )
        predict = lambda values: kmeans_predict(values, centroids)
    elif cluster_method == "gmm":
        model = GaussianMixture(
            n_components=regular_clusters, n_init=5,
            random_state=seed, reg_covar=gmm_reg_covar,
            covariance_type=gmm_covariance_type,
        )
        fit_labels = model.fit_predict(fit_points.detach().cpu().numpy())
        fit_assignments = torch.from_numpy(fit_labels).long()
        predict = lambda values: torch.from_numpy(
            model.predict(values.detach().cpu().numpy())
        ).long()
    else:
        raise ValueError("cluster_method deve essere 'kmeans' oppure 'gmm'")
    evaluation_probabilities = None
    assignments = torch.full(
        (len(evaluation_embeddings),), -1, dtype=torch.long,
        device=evaluation_embeddings.device,
    )
    if len(evaluation_regular):
        assignments[evaluation_regular] = predict(
            evaluation_embeddings[evaluation_regular]
        )
        if cluster_method == "gmm":
            evaluation_probabilities = torch.zeros(
                (len(evaluation_embeddings), regular_clusters), dtype=torch.float32
            )
            evaluation_probabilities[evaluation_regular] = torch.from_numpy(
                model.predict_proba(
                    evaluation_embeddings[evaluation_regular].detach().cpu().numpy()
                )
            ).float()
    fit_quality = clustering_quality(
        fit_points, fit_assignments, silhouette_sample_size, seed
    )
    evaluation_quality = clustering_quality(
        evaluation_embeddings[evaluation_regular],
        assignments[evaluation_regular], silhouette_sample_size, seed,
    )
    fit_sizes = {
        str(cluster_id): int((fit_assignments == cluster_id).sum())
        for cluster_id in sorted(set(fit_assignments.detach().cpu().tolist()))
    }
    return assignments, fit_quality, evaluation_quality, fit_sizes, evaluation_probabilities


def validation_score_for_k(
    fit_embeddings: torch.Tensor,
    fit_regular: torch.Tensor,
    cluster_count: int,
    validation_fraction: float = 0.2,
    seed: int = 42,
    silhouette_sample_size: int | None = 2048,
    cluster_method: str = "kmeans",
    gmm_covariance_type: str = "full",
    gmm_reg_covar: float = 1e-6,
) -> tuple[dict, dict[str, int]]:
    """Score ``k`` on a temporal holdout carved out of the fit window.

    Centroids are learned on the earlier part of the fit embeddings and the
    score is computed only on the later part.  This gives a validation score
    for model selection without using the final evaluation window.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction deve essere compresa tra 0 e 1")
    # k conta solo i cluster appresi da K-Means; il gruppo coinbase-like è
    # separato e non viene contato.
    regular_clusters = cluster_count
    regular_embeddings = fit_embeddings[fit_regular]
    split = int(len(regular_embeddings) * (1.0 - validation_fraction))
    if split < regular_clusters or split >= len(regular_embeddings):
        raise ValueError(f"k={cluster_count} incompatibile con la validazione temporale")
    train_embeddings = regular_embeddings[:split]
    validation_embeddings = regular_embeddings[split:]
    if cluster_method == "kmeans":
        _, centroids = kmeans_fit(
            train_embeddings, n_clusters=regular_clusters, seed=seed
        )
        validation_assignments = kmeans_predict(validation_embeddings, centroids)
    elif cluster_method == "gmm":
        model = GaussianMixture(
            n_components=regular_clusters, n_init=5,
            random_state=seed, reg_covar=gmm_reg_covar,
            covariance_type=gmm_covariance_type,
        ).fit(train_embeddings.detach().cpu().numpy())
        validation_assignments = torch.from_numpy(
            model.predict(validation_embeddings.detach().cpu().numpy())
        ).long()
    else:
        raise ValueError("cluster_method deve essere 'kmeans' oppure 'gmm'")
    quality = clustering_quality(
        validation_embeddings, validation_assignments,
        silhouette_sample_size, seed,
    )
    sizes = summarize_cluster_sizes(validation_assignments)
    return quality, sizes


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
        if result.get("selection_min_cluster_fraction", result["min_cluster_fraction"])
        >= min_cluster_fraction
    ]
    candidates = valid or results
    selected = max(
        candidates,
        key=lambda result: result.get(
            "validation_silhouette_score",
            result.get("fit_silhouette_score", result["silhouette_score"]),
        )
        if result.get(
            "validation_silhouette_score",
            result.get("fit_silhouette_score", result["silhouette_score"]),
        ) == result.get(
            "validation_silhouette_score",
            result.get("fit_silhouette_score", result["silhouette_score"]),
        )
        else float("-inf"),
    )
    return selected, "silhouette_with_size_constraint" if valid else "size_fallback"
