"""Nomi delle feature nodali disponibili per ciascun graph mode."""

from __future__ import annotations

BASE_FEATURE_NAMES = [
    "incoming_degree",
    "outgoing_degree",
    "incoming_counterparties",
    "outgoing_counterparties",
    "received_output_count",
    "coinbase_received_count",
    "coinbase_received_amount",
    "spent_output_count",
    "unspent_output_count",
    "total_received",
    "total_sent",
    "net_flow",
    "estimated_balance",
    "first_seen_days",
    "last_seen_days",
    "active_span_days",
    "active_days",
    "activity_count",
    "coinjoin_score_sum",
    "coinjoin_score_avg",
    "coinjoin_candidate_count",
    "geolocation_utc_offset",
    "geolocation_activity_score",
]

WALLET_FEATURE_NAMES = [
    "wallet_cluster_size", "wallet_confidence", "wallet_is_singleton",
    "wallet_internal_transaction_count", "wallet_internal_amount",
    "wallet_internal_activity_ratio",
    "wallet_pagerank_basic", "wallet_pagerank_combined", "wallet_pagerank_paper",
]

ADDRESS_PAGERANK_FEATURE_NAMES = [
    "address_pagerank_basic", "address_pagerank_combined", "address_pagerank_paper",
]

GRAPH_METRIC_FEATURE_NAMES = [
    "hits_hub_score", "hits_authority_score",
    "community_size", "community_conductance",
    "community_internal_weight", "community_boundary_weight",
    "community_bridge_score",
    "utxo_spent_count", "utxo_mean_lifetime_days",
    "utxo_median_lifetime_days", "utxo_max_lifetime_days",
    "utxo_coin_days_destroyed",
    "motif_many_to_one_sent", "motif_one_to_many_sent",
    "motif_many_to_many_sent", "motif_many_to_one_received",
    "motif_one_to_many_received", "motif_many_to_many_received",
    "motif_transactions_as_source", "motif_transactions_as_destination",
]


def feature_names_for_mode(graph_mode: str) -> list[str]:
    """Restituisce le feature coerenti con la granularità del grafo."""
    if graph_mode == "address_wallet_feature":
        graph_mode = "address_wallet"
    if graph_mode == "address":
        return BASE_FEATURE_NAMES + ADDRESS_PAGERANK_FEATURE_NAMES + GRAPH_METRIC_FEATURE_NAMES
    if graph_mode == "address_wallet":
        return BASE_FEATURE_NAMES + WALLET_FEATURE_NAMES + ADDRESS_PAGERANK_FEATURE_NAMES + GRAPH_METRIC_FEATURE_NAMES
    if graph_mode == "wallet":
        return BASE_FEATURE_NAMES + WALLET_FEATURE_NAMES + GRAPH_METRIC_FEATURE_NAMES
    raise ValueError(
        "graph_mode deve essere 'address', 'address_wallet' oppure 'wallet'"
    )


