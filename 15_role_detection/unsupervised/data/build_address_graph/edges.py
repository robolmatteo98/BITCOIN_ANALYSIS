"""Aggregazione dei flussi in archi address-address."""

from __future__ import annotations

import pandas as pd


def aggregate_edges(flows: pd.DataFrame) -> pd.DataFrame:
    grouped = flows.groupby(["from_address", "to_address"], sort=False).agg(
        flow_count=("transaction_id", "size"),
        transaction_count=("transaction_id", "nunique"),
        total_amount=("flow_amount", "sum"),
        mean_amount=("flow_amount", "mean"),
        first_time=("time", "min"),
        last_time=("time", "max"),
    ).reset_index()
    grouped["edge_span_seconds"] = grouped["last_time"] - grouped["first_time"]
    return grouped
