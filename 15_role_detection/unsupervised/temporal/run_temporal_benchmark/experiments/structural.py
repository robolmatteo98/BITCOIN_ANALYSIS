"""Esperimenti con feature strutturali senza GNN."""

from __future__ import annotations

from pathlib import Path

from clustering import fit_cluster
from data import BenchmarkData
from data.quality import safe_silhouette
from reporting import save_experiment
from .common import common_report


def run_structural(data: BenchmarkData, seed_dir: Path, seed: int, clusters: int, feature_names: list[str]) -> list[dict]:
    rows = []
    for method in ("kmeans", "gmm", "agglomerative_ward"):
        train_labels, evaluation_labels, _ = fit_cluster(
            data.train_values, data.evaluation_values, method, clusters, seed
        )
        report = {
            **common_report("structural", seed, clusters, data),
            "method": method,
            "feature_names": feature_names,
            "train_silhouette": safe_silhouette(data.train_values, train_labels),
        }
        rows.append(save_experiment(
            seed_dir,
            f"structural_{method}",
            data.train_nodes.address,
            train_labels,
            data.evaluation_base,
            evaluation_labels,
            report,
        ))
    return rows
