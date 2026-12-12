"""Costruisce un grafo bipartito address--transaction dalla base v1."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch

from role_detection.v1.shared.feature_config import select_node_features
from role_detection.v1.shared.graph_builder import build_graph_data as build_v1_graph_data

from .data import BipartiteGraphData


TRANSACTION_FEATURE_NAMES = (
    "transaction_total_amount",
    "transaction_flow_count",
    "transaction_input_count",
    "transaction_output_count",
    "transaction_time_days",
)
EDGE_FEATURE_NAMES = (
    "relation_total_amount",
    "relation_flow_count",
    "relation_first_seen_days",
    "relation_last_seen_days",
    "relation_duration_days",
)


def _standardize(values: np.ndarray) -> torch.Tensor:
    transformed = np.sign(values) * np.log1p(np.abs(values))
    mean = transformed.mean(axis=0, keepdims=True)
    std = transformed.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return torch.tensor((transformed - mean) / std, dtype=torch.float32)


def _negative_pairs(
    address_count: int,
    transaction_count: int,
    positives: set[tuple[int, int]],
    seed: int,
) -> torch.Tensor:
    possible = address_count * transaction_count - len(positives)
    if possible < len(positives):
        raise ValueError("non ci sono abbastanza coppie address--transaction negative")
    generator = random.Random(seed)
    negatives: set[tuple[int, int]] = set()
    while len(negatives) < len(positives):
        pair = (generator.randrange(address_count), generator.randrange(transaction_count))
        if pair not in positives:
            negatives.add(pair)
    return torch.tensor(sorted(negatives), dtype=torch.long).T.contiguous()


def _relation_attributes(
    frame: pd.DataFrame,
    source: str,
    target: str,
    origin: float,
) -> tuple[torch.Tensor, list[tuple[str, str]]]:
    grouped = frame.groupby([source, target], sort=True).agg(
        total_amount=("flow_amount", "sum"),
        flow_count=("flow_amount", "size"),
        first_time=("time", "min"),
        last_time=("time", "max"),
    ).reset_index()
    values = np.column_stack([
        grouped["total_amount"].to_numpy(dtype=float),
        grouped["flow_count"].to_numpy(dtype=float),
        (grouped["first_time"] - origin).clip(lower=0).to_numpy(dtype=float) / 86400.0,
        (grouped["last_time"] - origin).clip(lower=0).to_numpy(dtype=float) / 86400.0,
        (grouped["last_time"] - grouped["first_time"]).clip(lower=0).to_numpy(dtype=float) / 86400.0,
    ])
    pairs = [
        (str(row._asdict()[source]), str(row._asdict()[target]))
        for row in grouped.itertuples(index=False)
    ]
    return _standardize(values), pairs


def build_bipartite_graph(
    flows: pd.DataFrame,
    address_features: pd.DataFrame,
    seed: int = 42,
    node_feature_mode: str = "light",
    coinbase_mode: str = "keep",
) -> BipartiteGraphData:
    """Costruisce la rappresentazione bipartita mantenendo i nodi della v1."""
    if flows.empty:
        raise ValueError("nessun flusso utilizzabile")
    required = {"from_address", "to_address", "flow_amount", "time", "transaction_id"}
    missing = required - set(flows.columns)
    if missing:
        raise ValueError("colonne mancanti nei flussi: " + ", ".join(sorted(missing)))

    base = build_v1_graph_data(
        flows,
        address_features,
        seed=seed,
        graph_mode="address",
        matrix_format="sparse",
    )
    selected = select_node_features(base.feature_names, node_feature_mode)
    if coinbase_mode == "drop_all":
        selected = [name for name in selected if not name.startswith("coinbase_received_")]
    selected_indices = [base.feature_names.index(name) for name in selected]
    address_X = base.X[:, selected_indices]

    frame = flows.dropna(subset=["from_address", "to_address", "transaction_id"]).copy()
    frame["from_address"] = frame["from_address"].astype(str)
    frame["to_address"] = frame["to_address"].astype(str)
    frame["transaction_id"] = frame["transaction_id"].astype(int)
    frame["flow_amount"] = pd.to_numeric(frame["flow_amount"], errors="coerce").fillna(0.0)
    frame["time"] = pd.to_numeric(frame["time"], errors="coerce").fillna(0.0)

    address_names = list(base.node_names)
    transaction_ids = sorted(frame["transaction_id"].unique().tolist())
    transaction_names = [f"tx_{value}" for value in transaction_ids]
    address_to_id = {name: index for index, name in enumerate(address_names)}
    transaction_to_id = {value: index for index, value in enumerate(transaction_ids)}
    frame["transaction_name"] = frame["transaction_id"].map(lambda value: f"tx_{value}")

    origin = float(frame["time"].min())
    tx_stats = frame.groupby("transaction_id", sort=True).agg(
        total_amount=("flow_amount", "sum"),
        flow_count=("flow_amount", "size"),
        input_count=("from_address", "nunique"),
        output_count=("to_address", "nunique"),
        first_time=("time", "min"),
    ).reindex(transaction_ids)
    tx_values = np.column_stack([
        tx_stats["total_amount"].to_numpy(dtype=float),
        tx_stats["flow_count"].to_numpy(dtype=float),
        tx_stats["input_count"].to_numpy(dtype=float),
        tx_stats["output_count"].to_numpy(dtype=float),
        (tx_stats["first_time"] - origin).clip(lower=0).to_numpy(dtype=float) / 86400.0,
    ])

    a2t_attr, a2t_pairs_names = _relation_attributes(
        frame, "from_address", "transaction_name", origin
    )
    t2a_attr, t2a_pairs_names = _relation_attributes(
        frame, "transaction_name", "to_address", origin
    )
    a2t_pairs = torch.tensor([
        [address_to_id[address], transaction_to_id[int(tx_name[3:])]]
        for address, tx_name in a2t_pairs_names
    ], dtype=torch.long).T.contiguous()
    t2a_pairs = torch.tensor([
        [transaction_to_id[int(tx_name[3:])], address_to_id[address]]
        for tx_name, address in t2a_pairs_names
    ], dtype=torch.long).T.contiguous()

    positives = set((int(a), int(t)) for a, t in a2t_pairs.T.tolist())
    negatives = _negative_pairs(len(address_names), len(transaction_names), positives, seed)
    labels = torch.cat([
        torch.ones(a2t_pairs.shape[1]),
        torch.zeros(negatives.shape[1]),
    ])
    coinbase_addresses = base.coinbase_nodes.clone()
    return BipartiteGraphData(
        address_names=address_names,
        transaction_names=transaction_names,
        address_feature_names=selected,
        transaction_feature_names=list(TRANSACTION_FEATURE_NAMES),
        address_X=address_X,
        transaction_X=_standardize(tx_values),
        address_to_transaction=a2t_pairs,
        transaction_to_address=t2a_pairs,
        address_to_transaction_attr=a2t_attr,
        transaction_to_address_attr=t2a_attr,
        positive_pairs=a2t_pairs,
        negative_pairs=negatives,
        labels=labels,
        coinbase_addresses=coinbase_addresses,
        role_features=base.role_features,
        role_feature_names=list(base.role_feature_names or base.feature_names),
    )
