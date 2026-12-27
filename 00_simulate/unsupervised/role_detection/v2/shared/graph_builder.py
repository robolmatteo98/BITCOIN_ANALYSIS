"""Build v2 graph data by extending the v1 node representation with edge attributes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from importlib import import_module

build_v1_graph_data = import_module(
    "role_detection.v1.shared.graph_builder"
).build_graph_data
GraphData = import_module("role_detection.v1.shared.data").GraphData
from .edge_features import EdgeFeatureScaler
from role_detection.v1.shared.feature_config import select_node_features


EDGE_FEATURE_NAMES = [
    "edge_total_amount",
    "edge_flow_count",
    "edge_transaction_count",
    "edge_mean_amount",
    "edge_min_amount",
    "edge_max_amount",
    "edge_first_seen_days",
    "edge_last_seen_days",
    "edge_duration_days",
    "edge_frequency",
    "edge_reciprocity",
]


def _edge_statistics(flows: pd.DataFrame) -> dict[tuple[str, str], list[float]]:
    frame = flows.dropna(subset=["from_address", "to_address"]).copy()
    if frame.empty:
        return {}
    frame["from_address"] = frame["from_address"].astype(str)
    frame["to_address"] = frame["to_address"].astype(str)
    frame["flow_amount"] = pd.to_numeric(frame["flow_amount"], errors="coerce").fillna(0.0)
    frame["time"] = pd.to_numeric(frame["time"], errors="coerce").fillna(0.0)
    grouped = frame.groupby(["from_address", "to_address"], sort=False)
    stats = grouped.agg(
        total_amount=("flow_amount", "sum"),
        flow_count=("flow_amount", "size"),
        transaction_count=("transaction_id", "nunique") if "transaction_id" in frame else ("flow_amount", "size"),
        mean_amount=("flow_amount", "mean"),
        min_amount=("flow_amount", "min"),
        max_amount=("flow_amount", "max"),
        first_time=("time", "min"),
        last_time=("time", "max"),
    ).reset_index()
    origin = float(frame["time"].min())
    scale = 86400.0
    stats["first_seen_days"] = (stats["first_time"] - origin).clip(lower=0.0) / scale
    stats["last_seen_days"] = (stats["last_time"] - origin).clip(lower=0.0) / scale
    stats["duration_days"] = (stats["last_time"] - stats["first_time"]).clip(lower=0.0) / scale
    stats["frequency"] = stats["transaction_count"] / stats["duration_days"].clip(lower=1.0)
    amounts = stats.set_index(["from_address", "to_address"])["total_amount"]
    stats["reciprocity"] = [
        min(float(amounts.get((dst, src), 0.0)), float(amount)) / max(float(amount), 1e-12)
        for (src, dst), amount in zip(
            zip(stats["from_address"], stats["to_address"]), stats["total_amount"]
        )
    ]
    return {
        (str(row.from_address), str(row.to_address)): [float(getattr(row, name)) for name in (
            "total_amount", "flow_count", "transaction_count", "mean_amount",
            "min_amount", "max_amount", "first_seen_days", "last_seen_days",
            "duration_days", "frequency", "reciprocity",
        )]
        for row in stats.itertuples(index=False)
    }


def _transform_edge_features(
    values: np.ndarray,
    scaler: EdgeFeatureScaler | None = None,
) -> tuple[torch.Tensor, EdgeFeatureScaler]:
    tensor = torch.tensor(values, dtype=torch.float32)
    scaler = scaler or EdgeFeatureScaler.fit(tensor)
    return scaler.transform(tensor), scaler


def build_graph_data(
    flows: pd.DataFrame,
    address_features: pd.DataFrame,
    seed: int = 42,
    graph_mode: str = "address",
    matrix_format: str = "sparse",
    edge_scaler: EdgeFeatureScaler | None = None,
    node_feature_mode: str = "rich",
    coinbase_mode: str = "keep",
) -> GraphData:
    """Build v2 data while preserving the exact v1 node graph and negatives."""
    # Make the input order independent of database cursor order. This is
    # essential because v1 assigns node IDs in first-seen order.
    flow_sort = [column for column in ("transaction_id", "time", "from_address", "to_address") if column in flows]
    if flow_sort:
        flows = flows.sort_values(flow_sort, kind="mergesort").reset_index(drop=True)
    if "address" in address_features:
        address_features = address_features.sort_values("address", kind="mergesort").reset_index(drop=True)
    data = build_v1_graph_data(
        flows, address_features, seed=seed, graph_mode=graph_mode,
        matrix_format=matrix_format,
    )
    node_to_id = {name: index for index, name in enumerate(data.node_names)}
    stats = _edge_statistics(flows)
    if data.P.is_sparse:
        edge_index = data.P.coalesce().indices()
    else:
        edge_index = (data.P > 0).nonzero(as_tuple=True)
        edge_index = torch.stack(edge_index)
    values = []
    for target, source in edge_index.t().tolist():
        source_name = data.node_names[source]
        target_name = data.node_names[target]
        values.append(stats.get((source_name, target_name), [0.0] * 11))
    edge_attr, fitted_scaler = _transform_edge_features(
        np.asarray(values, dtype=np.float32), scaler=edge_scaler
    )
    data.edge_index = edge_index.contiguous()
    data.edge_attr = edge_attr
    data.edge_scaler = fitted_scaler
    # Conserviamo la rappresentazione completa per l'interpretazione dei
    # cluster. La selezione successiva modifica soltanto X, cioè l'ingresso
    # dell'encoder: non perdiamo le feature escluse dall'ablation study.
    data.role_feature_names = list(data.feature_names)
    selected_features = select_node_features(
        data.feature_names, node_feature_mode, graph_mode=graph_mode
    )
    if coinbase_mode == "drop_all":
        selected_features = [
            name for name in selected_features
            if not name.startswith("coinbase_received_")
        ]
    selected_indices = [data.feature_names.index(name) for name in selected_features]
    data.X = data.X[:, selected_indices]
    data.feature_names = selected_features
    return data

