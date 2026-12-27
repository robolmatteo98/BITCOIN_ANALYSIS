"""Feature strutturali e transazionali dei nodi."""

from __future__ import annotations

import pandas as pd
import numpy as np


def build_node_features(
    flows: pd.DataFrame,
    grouped: pd.DataFrame,
    metrics: dict[str, dict],
) -> pd.DataFrame:
    outgoing = flows.groupby("from_address").agg(
        out_flow_count=("transaction_id", "size"),
        out_transaction_count=("transaction_id", "nunique"),
        out_volume=("flow_amount", "sum"),
        out_counterparties=("to_address", "nunique"),
    )
    incoming = flows.groupby("to_address").agg(
        in_flow_count=("transaction_id", "size"),
        in_transaction_count=("transaction_id", "nunique"),
        in_volume=("flow_amount", "sum"),
        in_counterparties=("from_address", "nunique"),
    )
    features = outgoing.join(incoming, how="outer").fillna(0.0).rename_axis("address").reset_index()
    outgoing_edges = grouped.groupby("from_address").agg(
        out_edge_count=("to_address", "size"),
        out_edge_mean_amount=("total_amount", "mean"),
        out_edge_max_amount=("total_amount", "max"),
        out_edge_mean_span_seconds=("edge_span_seconds", "mean"),
    ).rename_axis("address").reset_index()
    incoming_edges = grouped.groupby("to_address").agg(
        in_edge_count=("from_address", "size"),
        in_edge_mean_amount=("total_amount", "mean"),
        in_edge_max_amount=("total_amount", "max"),
        in_edge_mean_span_seconds=("edge_span_seconds", "mean"),
    ).rename_axis("address").reset_index()
    features = (
        features.merge(outgoing_edges, on="address", how="left")
        .merge(incoming_edges, on="address", how="left")
        .fillna(0.0)
    )
    features["total_degree"] = features.out_counterparties + features.in_counterparties
    features["volume_total"] = features.out_volume + features.in_volume
    features["volume_net"] = features.out_volume - features.in_volume
    features["in_out_ratio"] = features.in_volume / features.out_volume.replace(0.0, np.nan)
    features["in_out_ratio"] = features["in_out_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if metrics.get("advanced_topology", False):
        features["pagerank"] = features.address.map(metrics["pagerank"]).fillna(0.0)
        features["betweenness"] = features.address.map(metrics["betweenness"]).fillna(0.0)
        features["kcore"] = features.address.map(metrics["kcore"]).fillna(0).astype(int)
        features["clustering_coefficient"] = features.address.map(metrics["clustering"]).fillna(0.0)
        features["component_size"] = features.address.map(metrics["component_sizes"]).fillna(1).astype(int)
    return features
