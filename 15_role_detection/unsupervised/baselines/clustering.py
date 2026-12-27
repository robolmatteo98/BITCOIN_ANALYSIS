"""Fit, valutazione e selezione del numero di cluster."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def evaluate_k(values: np.ndarray, k: int, seed: int) -> dict:
    labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(values)
    return {
        "k": k,
        "silhouette": float(silhouette_score(values, labels)),
        "davies_bouldin": float(davies_bouldin_score(values, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(values, labels)),
        "sizes": {
            str(int(cluster)): int(size)
            for cluster, size in zip(*np.unique(labels, return_counts=True))
        },
    }


def select_k(
    values: np.ndarray,
    min_k: int,
    max_k: int,
    seed: int,
 ) -> tuple[dict, list[dict]]:

    # prova tutte le combinazioni di k
    sweep = [evaluate_k(values, k, seed) for k in range(min_k, max_k + 1)]

    # sceglie il numero di cluster migliore
    selected = max(sweep, key=lambda row: row["silhouette"])
    return selected, sweep


def fit_labels(values: np.ndarray, clusters: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=clusters, n_init=20, random_state=seed).fit_predict(values)
