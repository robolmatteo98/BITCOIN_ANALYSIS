"""Configurazione delle feature nodali della role detection v1.

La v1 usa feature aggregate a livello di nodo. Le famiglie sono definite in
modo esplicito qui, mentre le tre configurazioni pubbliche ``minimal``,
``light`` e ``rich`` stabiliscono quali feature vengono fornite all'encoder.
"""

from __future__ import annotations


# Feature minima: il flag coinbase viene mantenuto per distinguere i nodi
# associati a una ricompensa di mining dagli altri nodi.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "minimal": (
        "coinbase_received_count",
    ),
    "structural": (
        "incoming_degree",
        "outgoing_degree",
        "incoming_counterparties",
        "outgoing_counterparties",
    ),
    "address_internal_structure": (
        "address_internal_in_degree",
        "address_internal_out_degree",
        "address_internal_in_amount",
        "address_internal_out_amount",
        "address_internal_activity_ratio",
    ),
    "economic": (
        "received_output_count",
        "spent_output_count",
        "coinbase_received_amount",
        "unspent_output_count",
        "total_received",
        "total_sent",
        "net_flow",
        "estimated_balance",
    ),
    "temporal": (
        "first_seen_days",
        "last_seen_days",
        "active_span_days",
        "active_days",
        "activity_count",
    ),
    "historical_context": (
        "context_incoming_degree",
        "context_outgoing_degree",
        "context_incoming_counterparties",
        "context_outgoing_counterparties",
        "context_received_output_count",
        "context_spent_output_count",
        "context_coinbase_received_count",
        "context_coinbase_received_amount",
        "context_total_received",
        "context_total_sent",
        "context_net_flow",
        "context_estimated_balance",
        "context_first_seen_days",
        "context_last_seen_days",
        "context_active_span_days",
        "context_active_days",
        "context_transaction_count",
        "context_has_history",
    ),
    "wallet": (
        "wallet_transaction_count",
        "wallet_cluster_size",
        "wallet_confidence",
        "wallet_is_singleton",
        "wallet_internal_transaction_count",
        "wallet_internal_amount",
        "wallet_internal_activity_ratio",
    ),
    "wallet_core": (
        "wallet_transaction_count",
        "wallet_cluster_size",
        "wallet_internal_transaction_count",
        "wallet_internal_amount",
        "wallet_internal_activity_ratio",
    ),
    "wallet_internal_structure": (
        "wallet_internal_active_address_count",
        "wallet_internal_edge_count",
        "wallet_internal_density",
        "wallet_internal_component_count",
        "wallet_internal_largest_component_fraction",
        "wallet_internal_reciprocal_edge_ratio",
    ),
    # Configurazione leggera mantenuta compatibile con l'ablation study già
    # eseguito: usa solo i metadati essenziali del wallet.
    "wallet_basic": (
        "wallet_cluster_size",
        "wallet_confidence",
        "wallet_is_singleton",
    ),
    "behavioral": (
        "coinjoin_score_sum",
        "coinjoin_score_avg",
        "coinjoin_candidate_count",
        "geolocation_utc_offset",
        "geolocation_activity_score",
    ),
    "centrality": (
        "wallet_pagerank_basic",
        "wallet_pagerank_combined",
        "wallet_pagerank_paper",
        "address_pagerank_basic",
        "address_pagerank_combined",
        "address_pagerank_paper",
        "hits_hub_score",
        "hits_authority_score",
    ),
    "address_centrality": (
        "address_pagerank_basic",
        "address_pagerank_combined",
        "address_pagerank_paper",
        "hits_hub_score",
        "hits_authority_score",
    ),
    "wallet_centrality": (
        "wallet_pagerank_basic",
        "wallet_pagerank_combined",
        "wallet_pagerank_paper",
        "hits_hub_score",
        "hits_authority_score",
    ),
    "graph_metrics": (
        "community_size",
        "community_conductance",
        "community_internal_weight",
        "community_boundary_weight",
        "community_bridge_score",
        "utxo_spent_count",
        "utxo_mean_lifetime_days",
        "utxo_median_lifetime_days",
        "utxo_max_lifetime_days",
        "utxo_coin_days_destroyed",
        "motif_many_to_one_sent",
        "motif_one_to_many_sent",
        "motif_many_to_many_sent",
        "motif_many_to_one_received",
        "motif_one_to_many_received",
        "motif_many_to_many_received",
        "motif_transactions_as_source",
        "motif_transactions_as_destination",
    ),
}


# Configurazioni pubbliche utilizzabili dalla CLI. ``rich`` mantiene il
# comportamento precedente: usa tutte le colonne disponibili nella v1.
FEATURE_CONFIGURATIONS: dict[str, tuple[str, ...] | None] = {
    "minimal": ("minimal", "structural"),
    "light": (
        "minimal",
        "structural",
        "economic",
        "temporal",
        "historical_context",
        "wallet",
        "wallet_basic",
    ),
    "rich": None,
    "rich_internal": None,
}

GRAPH_FEATURE_CONFIGURATIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "address": {
        "minimal": ("minimal", "structural"),
        "light": (
            "minimal", "structural", "economic", "temporal", "historical_context",
        ),
        "rich": (
            "minimal", "structural", "economic", "temporal", "historical_context",
            "behavioral", "address_centrality", "graph_metrics",
        ),
        "rich_internal": (
            "minimal", "structural", "economic", "temporal", "historical_context",
            "address_internal_structure", "behavioral", "address_centrality", "graph_metrics",
        ),
    },
    "wallet": {
        "minimal": ("minimal", "structural", "wallet_core"),
        "light": (
            "minimal", "structural", "economic", "temporal", "historical_context",
            "wallet_core", "wallet_basic",
        ),
        "rich": (
            "minimal", "structural", "economic", "temporal", "historical_context",
            "wallet", "behavioral", "wallet_centrality", "graph_metrics",
        ),
        "rich_internal": (
            "minimal", "structural", "economic", "temporal", "historical_context",
            "wallet", "wallet_internal_structure", "behavioral",
            "wallet_centrality", "graph_metrics",
        ),
    },
}

NODE_FEATURE_MODES = tuple(FEATURE_CONFIGURATIONS)


def selected_feature_groups(mode: str, graph_mode: str = "address") -> tuple[str, ...]:
    """Restituisce le famiglie incluse in una configurazione."""
    if graph_mode not in GRAPH_FEATURE_CONFIGURATIONS:
        raise ValueError(f"graph_mode non valido: {graph_mode}")
    if mode not in GRAPH_FEATURE_CONFIGURATIONS[graph_mode]:
        available = ", ".join(NODE_FEATURE_MODES)
        raise ValueError(
            f"modalità node-features non valida: {mode}. Valori disponibili: {available}"
        )
    return GRAPH_FEATURE_CONFIGURATIONS[graph_mode][mode]


def select_node_features(
    all_features: list[str], mode: str, graph_mode: str = "address"
) -> list[str]:
    """Seleziona le colonne nodali usate dall'encoder.

    L'ordine segue quello delle famiglie e ogni feature viene inserita una
    sola volta. Le colonne non disponibili per il ``graph_mode`` corrente
    vengono ignorate.
    """
    groups = selected_feature_groups(mode, graph_mode)
    available = set(all_features)
    selected: list[str] = []
    for group in groups:
        for feature in FEATURE_GROUPS[group]:
            if feature in available and feature not in selected:
                selected.append(feature)
    if not selected:
        raise ValueError(f"nessuna feature disponibile per la modalità '{mode}'")
    return selected


