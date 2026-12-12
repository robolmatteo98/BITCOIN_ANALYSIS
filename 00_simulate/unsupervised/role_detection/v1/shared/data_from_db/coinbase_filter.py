"""Varianti controllate per valutare l'impatto delle transazioni coinbase."""

from __future__ import annotations

from typing import Any

import pandas as pd


COINBASE_MODES = ("keep", "drop_all", "drop_only")


def apply_coinbase_mode(
    flows: pd.DataFrame,
    features: pd.DataFrame,
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Applica una variante riproducibile al dataset già caricato.

    ``keep`` conserva il comportamento attuale. ``drop_all`` rimuove i flussi
    coinbase, azzera le feature coinbase e rimuove i nodi presenti soltanto
    nelle ricompense coinbase. ``drop_only`` rimuove gli stessi nodi, ma
    mantiene le informazioni coinbase degli indirizzi che hanno anche attività
    non coinbase.
    """
    if mode not in COINBASE_MODES:
        raise ValueError(f"modalità coinbase non valida: {mode}")

    result_flows = flows.copy()
    result_features = features.copy()
    coinbase_mask = (
        result_flows["is_coinbase"].fillna(False).astype(bool)
        if "is_coinbase" in result_flows
        else pd.Series(False, index=result_flows.index)
    )

    coinbase_counts = (
        pd.to_numeric(
            result_features["coinbase_received_count"], errors="coerce"
        ).fillna(0)
        if "coinbase_received_count" in result_features
        else pd.Series(0, index=result_features.index)
    )
    coinbase_addresses = (
        set(result_features.loc[coinbase_counts > 0, "address"].astype(str))
        if "address" in result_features
        else set()
    )
    regular_flows = result_flows.loc[~coinbase_mask]
    regular_addresses: set[str] = set()
    for column in ("from_address", "to_address"):
        if column in regular_flows:
            regular_addresses.update(
                regular_flows.loc[regular_flows[column].notna(), column].astype(str)
            )
    coinbase_only_addresses = coinbase_addresses - regular_addresses

    if mode in ("drop_all", "drop_only"):
        result_flows = result_flows.loc[~coinbase_mask].copy()
    if mode in ("drop_all", "drop_only") and "address" in result_features:
        result_features = result_features.loc[
            ~result_features["address"].astype(str).isin(coinbase_only_addresses)
        ].copy()
    if mode == "drop_all":
        for column in ("coinbase_received_count", "coinbase_received_amount"):
            if column in result_features:
                result_features[column] = 0.0

    metadata = {
        "mode": mode,
        "original_coinbase_flow_rows": int(coinbase_mask.sum()),
        "coinbase_address_count": int(len(coinbase_addresses)),
        "coinbase_only_address_count": int(len(coinbase_only_addresses)),
        "removed_coinbase_only_addresses": (
            int(len(coinbase_only_addresses))
            if mode in ("drop_all", "drop_only")
            else 0
        ),
    }
    return result_flows, result_features, metadata

