"""Esperimenti con GNN standard."""

from __future__ import annotations

from pathlib import Path

import torch

from clustering import fit_cluster
from data import BenchmarkData
from data.quality import safe_silhouette
from reporting import save_experiment
from training import seed_everything, train_standard
from .common import common_report, training_report


def run_standard_gnn(data: BenchmarkData, seed_dir: Path, seed: int, clusters: int, epochs: int, training_config: dict) -> list[dict]:
    rows = []
    for architecture in ("graphsage", "gcn", "gat"):
        seed_everything(seed)
        model = train_standard(data.train_x, data.edge_index, architecture, epochs, seed, **training_config)
        with torch.no_grad():
            train_embeddings = model(data.train_x, data.edge_index).cpu().numpy()
            union_embeddings = model(data.evaluation_x, data.edge_index).cpu().numpy()
            evaluation_embeddings = union_embeddings[data.eval_positions]
        train_labels, evaluation_labels, _ = fit_cluster(
            train_embeddings, evaluation_embeddings, "kmeans", clusters, seed
        )
        report = {
            **common_report("gnn_standard", seed, clusters, data),
            **training_report(model),
            "architecture": architecture,
            "train_silhouette": safe_silhouette(train_embeddings, train_labels),
        }
        rows.append(save_experiment(
            seed_dir,
            f"gnn_standard_{architecture}",
            data.train_nodes.address,
            train_labels,
            data.evaluation_base,
            evaluation_labels,
            report,
        ))
    return rows
