"""Trasformazione dei flussi address-level in flussi wallet-level."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_address_to_wallet(mapping_path: Path) -> dict[str, str]:
    mapping = pd.read_csv(mapping_path, dtype={"address": str})
    required = {"address", "wallet_id"}
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"mapping wallet incompleto: colonne mancanti {sorted(missing)}")
    mapping = mapping.dropna(subset=["address", "wallet_id"]).copy()
    return {
        str(row.address): f"wallet_{int(row.wallet_id)}"
        for row in mapping.itertuples(index=False)
    }


def transform_flows(flows: pd.DataFrame, mapping_path: Path) -> pd.DataFrame:
    """Aggrega i flussi per coppia wallet e transazione.

    I self-loop wallet-to-wallet sono mantenuti nel CSV: il builder condiviso
    li conserva per le feature descrittive ma li esclude dalla topologia.
    """
    address_to_wallet = load_address_to_wallet(mapping_path)
    result = flows.copy()

    def resolve(value: object) -> str | None:
        if pd.isna(value):
            return None
        address = str(value)
        return address_to_wallet.get(address, f"wallet_singleton_{address}")

    result["from_address"] = result["from_address"].map(resolve)
    result["to_address"] = result["to_address"].map(resolve)
    result = result.dropna(subset=["from_address", "to_address"]).copy()

    group_columns = ["transaction_id", "from_address", "to_address"]
    aggregations: dict[str, str] = {"flow_amount": "sum"}
    for column in ("time", "is_coinbase"):
        if column in result.columns:
            aggregations[column] = "min" if column == "time" else "max"
    result = result.groupby(group_columns, as_index=False).agg(aggregations)

    transaction_stats = result.groupby("transaction_id").agg(
        tx_sources=("from_address", "nunique"),
        tx_destinations=("to_address", "nunique"),
        tx_total_amount=("flow_amount", "sum"),
    )
    result = result.merge(transaction_stats, on="transaction_id", how="left")
    result["motif"] = "one_to_one"
    many_to_one = (result.tx_sources > 1) & (result.tx_destinations == 1)
    one_to_many = (result.tx_sources == 1) & (result.tx_destinations > 1)
    many_to_many = (result.tx_sources > 1) & (result.tx_destinations > 1)
    result.loc[many_to_one, "motif"] = "many_to_one"
    result.loc[one_to_many, "motif"] = "one_to_many"
    result.loc[many_to_many, "motif"] = "many_to_many"
    return result


def transform_csv(input_path: Path, output_path: Path, mapping_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transform_flows(pd.read_csv(input_path), mapping_path).to_csv(
        output_path, index=False
    )

