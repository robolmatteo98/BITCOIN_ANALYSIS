"""Trasformazione e standardizzazione delle feature nodali."""

from __future__ import annotations

import numpy as np
import pandas as pd

def _standardize(values: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applica log1p alle code lunghe e restituisce valori grezzi e standardizzati."""
    transformed = values.copy()

    # I conteggi, gli importi e le durate sono spesso molto sbilanciati.
    non_negative_columns = [
        "incoming_degree", "outgoing_degree", "incoming_counterparties",
        "outgoing_counterparties", "received_output_count",
        "coinbase_received_count", "coinbase_received_amount",
        "spent_output_count",
        "unspent_output_count", "total_received", "total_sent", "estimated_balance",
        "first_seen_days", "last_seen_days", "active_span_days", "active_days",
        "activity_count", "coinjoin_score_sum", "coinjoin_score_avg",
        "coinjoin_candidate_count", "geolocation_activity_score",
        "context_incoming_degree", "context_outgoing_degree",
        "context_incoming_counterparties", "context_outgoing_counterparties",
        "context_received_output_count", "context_spent_output_count",
        "context_coinbase_received_count", "context_coinbase_received_amount",
        "context_total_received", "context_total_sent",
        "context_estimated_balance", "context_first_seen_days",
        "context_last_seen_days", "context_active_span_days",
        "context_active_days", "context_transaction_count", "context_has_history",
        "wallet_transaction_count", "wallet_cluster_size", "wallet_confidence", "wallet_is_singleton",
        "wallet_internal_transaction_count", "wallet_internal_amount",
        "wallet_internal_activity_ratio",
        "wallet_pagerank_basic", "wallet_pagerank_combined", "wallet_pagerank_paper",
        "address_pagerank_basic", "address_pagerank_combined", "address_pagerank_paper",
        "hits_hub_score", "hits_authority_score", "community_size",
        "community_conductance", "community_internal_weight",
        "community_boundary_weight", "community_bridge_score",
        "utxo_spent_count", "utxo_mean_lifetime_days",
        "utxo_median_lifetime_days", "utxo_max_lifetime_days",
        "utxo_coin_days_destroyed", "motif_many_to_one_sent",
        "motif_one_to_many_sent", "motif_many_to_many_sent",
        "motif_many_to_one_received", "motif_one_to_many_received",
        "motif_many_to_many_received", "motif_transactions_as_source",
        "motif_transactions_as_destination",
    ]
    for column in non_negative_columns:
        if column in transformed:
            transformed[column] = np.log1p(transformed[column].clip(lower=0.0))

    # Manteniamo il segno del flusso netto, comprimendone la scala.
    transformed["net_flow"] = np.sign(transformed["net_flow"]) * np.log1p(
        np.abs(transformed["net_flow"])
    )
    if "context_net_flow" in transformed:
        transformed["context_net_flow"] = (
            np.sign(transformed["context_net_flow"])
            * np.log1p(np.abs(transformed["context_net_flow"]))
        )

    means = transformed.mean(axis=0)
    stds = transformed.std(axis=0, ddof=0).replace(0, 1.0)
    standardized = (transformed - means) / stds
    return transformed, standardized

