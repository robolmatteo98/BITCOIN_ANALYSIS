"""Controlli di qualità sui dati usati dalla role detection v1."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _column_null_count(frame: pd.DataFrame) -> dict[str, int]:
    """Conta i valori nulli per colonna senza includere l'indice."""
    return {
        str(column): int(value)
        for column, value in frame.isna().sum().items()
        if int(value) > 0
    }


def _feature_diagnostics(features: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Calcola una diagnostica compatta sulle feature numeriche."""
    diagnostics: dict[str, dict[str, Any]] = {}
    for column in features.columns:
        if column == "address":
            continue

        values = pd.to_numeric(features[column], errors="coerce")
        non_null = values.dropna()
        if non_null.empty:
            diagnostics[column] = {
                "null_count": int(values.isna().sum()),
                "nonzero_count": 0,
                "distinct_count": 0,
                "constant": True,
            }
            continue

        diagnostics[column] = {
            "null_count": int(values.isna().sum()),
            "nonzero_count": int((non_null != 0).sum()),
            "distinct_count": int(non_null.nunique(dropna=True)),
            "constant": bool(non_null.nunique(dropna=True) <= 1),
            "min": float(non_null.min()),
            "max": float(non_null.max()),
        }
    return diagnostics


def validate_v1_dataset(
    flows: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, Any]:
    """Restituisce controlli riproducibili sul campione caricato.

    La coinbase viene identificata dal flag costruito in ``dataset.py``, che
    usa la presenza di un input con ``prev_transaction_id IS NULL``.
    """
    coinbase_mask = (
        flows["is_coinbase"].fillna(False).astype(bool)
        if "is_coinbase" in flows
        else pd.Series(False, index=flows.index)
    )
    transaction_ids = (
        flows["transaction_id"].dropna().astype(int).unique()
        if "transaction_id" in flows
        else []
    )
    coinbase_transaction_ids = (
        flows.loc[coinbase_mask, "transaction_id"].dropna().astype(int).unique()
        if "transaction_id" in flows
        else []
    )

    feature_diagnostics = _feature_diagnostics(features)
    constant_features = [
        name for name, values in feature_diagnostics.items() if values["constant"]
    ]
    all_zero_features = [
        name
        for name, values in feature_diagnostics.items()
        if values["nonzero_count"] == 0
    ]

    coinbase_counts = (
        pd.to_numeric(features["coinbase_received_count"], errors="coerce").fillna(0)
        if "coinbase_received_count" in features
        else pd.Series(0, index=features.index)
    )
    coinbase_addresses = (
        set(features.loc[coinbase_counts > 0, "address"].astype(str))
        if "address" in features
        else set()
    )

    # Per distinguere i destinatari coinbase realmente attivi dai nodi che
    # compaiono soltanto come ricompensa di mining, ignoriamo i flussi coinbase.
    regular_flows = flows.loc[~coinbase_mask]
    regular_flow_addresses = set()
    if not regular_flows.empty:
        for column in ("from_address", "to_address"):
            if column in regular_flows:
                regular_flow_addresses.update(
                    regular_flows.loc[regular_flows[column].notna(), column].astype(str)
                )
    active_coinbase_addresses = coinbase_addresses & regular_flow_addresses
    coinbase_only_addresses = coinbase_addresses - regular_flow_addresses

    return {
        "flow_rows": int(len(flows)),
        "feature_rows": int(len(features)),
        "transaction_count": int(len(transaction_ids)),
        "coinbase_transaction_count": int(len(coinbase_transaction_ids)),
        "non_coinbase_transaction_count": int(
            len(transaction_ids) - len(coinbase_transaction_ids)
        ),
        "coinbase_transaction_fraction": (
            float(len(coinbase_transaction_ids) / len(transaction_ids))
            if len(transaction_ids) > 0
            else 0.0
        ),
        "coinbase_flow_rows": int(coinbase_mask.sum()),
        "coinbase_address_count": len(coinbase_addresses),
        "coinbase_active_address_count": len(active_coinbase_addresses),
        "coinbase_only_address_count": len(coinbase_only_addresses),
        "regular_flow_address_count": len(regular_flow_addresses),
        "flow_null_counts": _column_null_count(flows),
        "feature_null_counts": _column_null_count(features),
        "constant_features": constant_features,
        "all_zero_features": all_zero_features,
        "feature_diagnostics": feature_diagnostics,
    }


