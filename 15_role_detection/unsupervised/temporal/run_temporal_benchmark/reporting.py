"""Salvataggio degli assignment e dei report del benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def save_experiment(
    seed_dir: Path,
    prefix: str,
    train_addresses: pd.Series,
    train_labels,
    evaluation_base: pd.DataFrame,
    evaluation_labels,
    report: dict,
) -> dict:
    train_frame = pd.DataFrame({"address": train_addresses, "cluster": train_labels})
    evaluation_frame = evaluation_base.copy()
    evaluation_frame["cluster"] = evaluation_labels
    train_frame.to_csv(seed_dir / f"{prefix}_train_assignments.csv", index=False)
    evaluation_frame.to_csv(seed_dir / f"{prefix}_evaluation_assignments.csv", index=False)
    (seed_dir / f"{prefix}_report.json").write_text(json.dumps(report, indent=2))
    return {
        **report,
        "evaluation_cluster_distribution": json.dumps(
            evaluation_frame.cluster.value_counts().sort_index().to_dict()
        ),
        "unseen_cluster_distribution": json.dumps(
            evaluation_frame[evaluation_frame.is_unseen].cluster.value_counts().sort_index().to_dict()
        ),
    }


def build_metadata(args, data) -> dict:
    return {
        "protocol": "strict_temporal_train_fit_frozen_centroids",
        "train_graph": str(args.train_graph),
        "future_flows": str(args.future_flows),
        "train_flows": str(args.train_flows),
        "population": args.population,
        "seeds": args.seeds,
        "clusters": args.clusters,
        "epochs": args.epochs,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "ema_alpha": args.ema_alpha,
        "min_delta": args.min_delta,
        "train_addresses": len(data.train_nodes),
        "future_addresses": len(data.future_addresses),
        "unseen_addresses": len(data.unseen),
        "future_edges_used_in_message_passing": 0,
        "feature_policy": "minimal features; evaluation features are cumulative train history plus evaluation flows",
    }
