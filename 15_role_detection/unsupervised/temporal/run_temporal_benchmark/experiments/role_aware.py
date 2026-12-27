"""Esperimenti con GNN role-aware."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from clustering import fit_cluster
from data import BenchmarkData
from data.quality import safe_silhouette
from reporting import save_experiment
from training import seed_everything, train_role
from .common import common_report, training_report


def run_role_aware_gnn(
    data: BenchmarkData,
    seed_dir: Path,
    seed: int,
    clusters: int,
    epochs: int,
    feature_names: list[str],
    include_placebo: bool,
    training_config: dict,
) -> list[dict]:
    rows = []
    role_modes = ["structural"] + (["random"] if include_placebo else [])
    for architecture in ("graphsage", "gcn", "gat", "mpnn"):
        for positive_mode in role_modes:
            seed_everything(seed)
            model = train_role(
                data.train_x,
                data.edge_index,
                data.edge_attr,
                architecture,
                positive_mode,
                epochs,
                5,
                seed,
                **training_config,
            )
            with torch.no_grad():
                train_embeddings = F.normalize(
                    model(data.train_x, data.edge_index, data.edge_attr), dim=1
                ).cpu().numpy()
                union_embeddings = F.normalize(
                    model(data.evaluation_x, data.edge_index, data.edge_attr), dim=1
                ).cpu().numpy()
                evaluation_embeddings = union_embeddings[data.eval_positions]
            train_labels, evaluation_labels, _ = fit_cluster(
                train_embeddings, evaluation_embeddings, "kmeans", clusters, seed
            )
            report = {
                **common_report("gnn_role_aware", seed, clusters, data),
                **training_report(model),
                "architecture": architecture,
                "positive_mode": positive_mode,
                "feature_names": feature_names,
                "train_silhouette": safe_silhouette(train_embeddings, train_labels),
            }
            rows.append(save_experiment(
                seed_dir,
                f"gnn_role_aware_{architecture}_{positive_mode}",
                data.train_nodes.address,
                train_labels,
                data.evaluation_base,
                evaluation_labels,
                report,
            ))
    return rows
