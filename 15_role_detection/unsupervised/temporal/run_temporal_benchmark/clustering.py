"""Clustering con fit sul training e assegnamento congelato."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler


def fit_cluster(train_values: np.ndarray, all_values: np.ndarray, method: str, clusters: int, seed: int):
    scaler = RobustScaler().fit(train_values)
    train_space = scaler.transform(train_values)
    all_space = scaler.transform(all_values)
    if method == "kmeans":
        estimator = KMeans(n_clusters=clusters, n_init=20, random_state=seed).fit(train_space)
        train_labels = estimator.labels_
        eval_labels = estimator.predict(all_space)
    elif method == "gmm":
        estimator = GaussianMixture(
            n_components=clusters,
            n_init=10,
            random_state=seed,
            reg_covar=1e-4,
        ).fit(train_space)
        train_labels = estimator.predict(train_space)
        eval_labels = estimator.predict(all_space)
    else:
        estimator = AgglomerativeClustering(n_clusters=clusters, linkage="ward").fit(train_space)
        train_labels = estimator.labels_
        centroids = np.vstack([
            train_space[train_labels == cluster].mean(axis=0)
            for cluster in range(clusters)
        ])
        eval_labels = (
            ((all_space[:, None, :] - centroids[None, :, :]) ** 2)
            .sum(axis=2)
            .argmin(axis=1)
        )
    return train_labels.astype(int), eval_labels.astype(int), scaler
