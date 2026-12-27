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
    "address_internal_in_degree", "address_internal_out_degree",
    "address_internal_in_amount", "address_internal_out_amount",
    "address_internal_activity_ratio",
    "context_incoming_degree", "context_outgoing_degree",
    "context_incoming_counterparties", "context_outgoing_counterparties",
    "context_received_output_count", "context_spent_output_count",
    "context_coinbase_received_count", "context_coinbase_received_amount",
    "context_total_received", "context_total_sent",
    "context_net_flow", "context_estimated_balance",
    "context_first_seen_days", "context_last_seen_days",
    "context_active_span_days", "context_active_days",
    "context_transaction_count", "context_has_history",
    "coinjoin_score_sum",
    "coinjoin_score_avg",
    "coinjoin_candidate_count",
    "geolocation_utc_offset",
    "geolocation_activity_score",
]

WALLET_FEATURE_NAMES = [
    "wallet_transaction_count",
    "wallet_cluster_size", "wallet_confidence", "wallet_is_singleton",
    "wallet_internal_transaction_count", "wallet_internal_amount",
    "wallet_internal_activity_ratio",
    "wallet_internal_active_address_count", "wallet_internal_edge_count",
    "wallet_internal_density", "wallet_internal_component_count",
    "wallet_internal_largest_component_fraction",
    "wallet_internal_reciprocal_edge_ratio",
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
    if graph_mode == "address":
        return BASE_FEATURE_NAMES + WALLET_FEATURE_NAMES + ADDRESS_PAGERANK_FEATURE_NAMES + GRAPH_METRIC_FEATURE_NAMES
    if graph_mode == "wallet":
        return BASE_FEATURE_NAMES + WALLET_FEATURE_NAMES + GRAPH_METRIC_FEATURE_NAMES
    raise ValueError(
        "graph_mode deve essere 'address' oppure 'wallet'"
    )



