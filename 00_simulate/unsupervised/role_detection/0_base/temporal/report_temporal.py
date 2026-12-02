"""Costruzione e persistenza del report temporale della pipeline base."""

from __future__ import annotations

import json
from pathlib import Path


def build_report(
    args,
    history_ids,
    analysis_ids,
    history_data,
    analysis_data,
    history_embeddings,
    analysis_embeddings,
    centroids,
    assignments,
    roles,
    silhouette,
) -> dict:
    """Costruisce il report separando metadati, storico e analisi."""
    return {
        "experiment": {
            "database": "from_env",
            "mode": "temporal",
            "entity": args.entity,
            "history_transaction_ids": history_ids,
            "analysis_transaction_ids": analysis_ids,
            "history_limit": args.history_limit,
            "analysis_limit": args.limit,
            "seed": args.seed,
            "architecture": args.model_name,
            "clusters": args.clusters,
            "history_nodes": len(history_data.node_names),
            "analysis_nodes": len(analysis_data.node_names),
            "silhouette_score": silhouette,
        },
        "history": {
            "nodes": history_data.node_names,
            "embeddings": history_embeddings.detach().cpu().tolist(),
            "centroids": centroids.detach().cpu().tolist(),
        },
        "analysis": {
            "nodes": analysis_data.node_names,
            "embeddings": analysis_embeddings.detach().cpu().tolist(),
            "assignments": assignments.detach().cpu().tolist(),
            "roles": {str(cluster_id): role for cluster_id, role in roles.items()},
        },
    }


def save_report(report: dict, output: Path) -> None:
    """Salva il report JSON creando la directory di destinazione."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
