"""Feature derivate dal mapping e dai riepiloghi wallet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def add_wallet_features(
    result: pd.DataFrame,
    wallet_map: Path | None,
    wallet_nodes: Path | None,
    wallet_summary: Path | None,
) -> pd.DataFrame:
    """Aggiunge a result le feature wallet disponibili."""
    if wallet_map is None or not wallet_map.exists():
        return result

    mapping = pd.read_csv(wallet_map, dtype={"address": str})
    mapping["address"] = mapping.address.astype(str)
    result = result.merge(mapping[["address", "wallet_id"]], on="address", how="left")

    if wallet_nodes is not None and wallet_nodes.exists():
        nodes = pd.read_csv(wallet_nodes)
        nodes.address = nodes.address.astype(str)
        wallet_columns = [column for column in nodes.columns if column not in {"wallet_id", "address"}]
        nodes = nodes.rename(columns={column: f"wallet_{column}" for column in wallet_columns})
        result = result.merge(nodes, on=["wallet_id", "address"], how="left")

    if wallet_summary is not None and wallet_summary.exists():
        summary = pd.read_csv(wallet_summary)
        summary_columns = [column for column in summary.columns if column != "split"]
        summary = summary[summary_columns].rename(
            columns={
                column: f"wallet_{column}"
                for column in summary_columns
                if column != "wallet_id"
            }
        )
        result = result.merge(summary, on="wallet_id", how="left")

    return result
