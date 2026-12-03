"""Diagnostiche descrittive del grafo wallet aggregato."""

from __future__ import annotations

import pandas as pd

def summarize_wallet_graph(
    wallet_flows: pd.DataFrame,
    wallet_features: pd.DataFrame,
) -> dict[str, int | float]:
    """Crea una diagnostica semplice del grafo wallet aggregato."""
    internal_transactions = wallet_features.get(
        "wallet_internal_transaction_count", pd.Series(dtype=float)
    )
    internal_amount = wallet_features.get(
        "wallet_internal_amount", pd.Series(dtype=float)
    )
    singleton_count = wallet_features.get(
        "wallet_is_singleton", pd.Series(dtype=float)
    )

    # PostgreSQL può restituire gli importi come Decimal. Convertiamo tutti i
    # valori prima della somma, così la diagnostica resta indipendente dal tipo
    # numerico usato dal driver del database.
    internal_amount = pd.to_numeric(internal_amount, errors="coerce").fillna(0.0)
    return {
        "wallet_node_count": int(len(wallet_features)),
        "external_edge_count": int(len(wallet_flows)),
        "internal_transaction_count": int(internal_transactions.sum()),
        "internal_amount": float(internal_amount.sum()),
        "singleton_wallet_count": int(singleton_count.sum()),
        "multi_address_wallet_count": int(
            (wallet_features.get("wallet_cluster_size", pd.Series(dtype=float)) > 1).sum()
        ),
    }
