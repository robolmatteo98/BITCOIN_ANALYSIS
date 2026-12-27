"""Metriche di qualità interne dei cluster del benchmark."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import silhouette_score


def safe_silhouette(values: np.ndarray, labels: np.ndarray) -> float | None:
    """Calcola la silhouette quando la partizione permette di definirla."""
    labels = np.asarray(labels)
    if len(labels) < 3 or len(np.unique(labels)) < 2:
        return None
    if len(np.unique(labels)) >= len(labels):
        return None
    return float(silhouette_score(values, labels))

