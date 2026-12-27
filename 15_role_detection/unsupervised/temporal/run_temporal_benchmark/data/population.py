"""Popolazione storica e futura del benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def aggregate_features(flows: pd.DataFrame, addresses: list[str], columns: list[str]) -> pd.DataFrame:
    """Calcola lo stato cumulativo fino alla fine della finestra passata."""
    flows = flows.copy()
    flows["from_address"] = flows["from_address"].fillna("").astype(str)
    flows["to_address"] = flows["to_address"].fillna("").astype(str)
    flows["flow_amount"] = pd.to_numeric(flows["flow_amount"], errors="coerce").fillna(0.0)
    address_index = pd.Index(addresses, dtype="string")
    relevant = flows[
        flows["from_address"].isin(address_index)
        | flows["to_address"].isin(address_index)
    ].copy()
    relevant["target"] = relevant["from_address"].where(
        relevant["from_address"].isin(address_index), relevant["to_address"]
    )
    outgoing = relevant[relevant["from_address"] == relevant["target"]]
    incoming = relevant[relevant["to_address"] == relevant["target"]]
    out = outgoing.groupby("target").agg(
        out_flow_count=("flow_amount", "size"),
        out_volume=("flow_amount", "sum"),
        out_counterparties=("to_address", "nunique"),
    )
    inc = incoming.groupby("target").agg(
        in_flow_count=("flow_amount", "size"),
        in_volume=("flow_amount", "sum"),
        in_counterparties=("from_address", lambda values: values.replace("", np.nan).nunique()),
    )
    result = pd.DataFrame(index=address_index).join(out).join(inc).fillna(0.0)
    result["total_degree"] = result["out_counterparties"] + result["in_counterparties"]
    result["volume_net"] = result["out_volume"] - result["in_volume"]
    result["in_out_ratio"] = (
        result["in_volume"] / result["out_volume"].replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    result = result.reset_index(names="address")
    return result[["address", *columns]].fillna(0.0)


def load_temporal_population(
    train_graph: Path,
    train_flows_path: Path,
    future_flows_path: Path,
    feature_names: list[str],
    population: str,
):
    train_nodes = pd.read_csv(train_graph / "node_features.csv")
    train_nodes["address"] = train_nodes["address"].astype(str)
    train_flows = pd.read_csv(train_flows_path)
    future = pd.read_csv(future_flows_path)
    if population == "both_endpoints":
        train_flows = train_flows.dropna(subset=["from_address", "to_address"]).copy()
        future = future.dropna(subset=["from_address", "to_address"]).copy()
    future_addresses = sorted(
        set(future["from_address"].dropna().astype(str))
        | set(future["to_address"].dropna().astype(str))
    )
    train_addresses = train_nodes["address"].tolist()
    unseen = sorted(set(future_addresses) - set(train_addresses))
    cumulative = pd.concat([train_flows, future], ignore_index=True)
    evaluation_nodes = aggregate_features(cumulative, future_addresses, feature_names)
    return train_nodes, train_flows, future, future_addresses, unseen, evaluation_nodes
