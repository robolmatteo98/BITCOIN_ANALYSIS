"""Clustering di densità con HDBSCAN."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def run_hdbscan(
    values: np.ndarray,
    min_cluster_size: int,
    min_samples: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Esegue HDBSCAN e calcola metriche sui soli punti non classificati come rumore."""
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = model.fit_predict(values)
    non_noise = labels != -1
    clusters = sorted(int(cluster) for cluster in np.unique(labels) if cluster != -1)
    sizes = {
        str(cluster): int(np.sum(labels == cluster))
        for cluster in clusters
    }
    sizes["noise"] = int(np.sum(~non_noise))

    report = {
        "algorithm": "hdbscan",
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "metric": "euclidean",
        "cluster_count": len(clusters),
        "noise_count": int(np.sum(~non_noise)),
        "noise_fraction": float(np.mean(~non_noise)),
        "sizes": sizes,
    }
    if len(clusters) >= 2 and int(np.sum(non_noise)) > len(clusters):
        clustered_values = values[non_noise]
        clustered_labels = labels[non_noise]
        report.update({
            "silhouette": float(silhouette_score(clustered_values, clustered_labels)),
            "davies_bouldin": float(davies_bouldin_score(clustered_values, clustered_labels)),
            "calinski_harabasz": float(calinski_harabasz_score(clustered_values, clustered_labels)),
        })
    else:
        report.update({
            "silhouette": None,
            "davies_bouldin": None,
            "calinski_harabasz": None,
        })
    return labels, report
