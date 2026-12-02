"""Configurazioni ordinate delle feature nodali della role detection v2.

La v2 usa due insiemi distinti di feature:

``X``
    colonne effettivamente fornite all'encoder GCN/GAT;

``role_features``
    rappresentazione completa, mantenuta nel ``GraphData`` per interpretare
    i cluster dopo il training.

Le configurazioni qui definite servono a costruire ablation study leggibili:
ogni esperimento può aggiungere o rimuovere un'intera famiglia di feature,
senza modificare la logica del grafo o dell'encoder.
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
    "wallet": (
        "wallet_cluster_size",
        "wallet_confidence",
        "wallet_is_singleton",
        "wallet_internal_transaction_count",
        "wallet_internal_amount",
        "wallet_internal_activity_ratio",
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
    "minimal": ("minimal",),
    "light": ("minimal", "wallet_basic"),
    "structural": ("minimal", "structural"),
    "economic": ("minimal", "economic"),
    "temporal": ("minimal", "temporal"),
    "wallet": ("minimal", "wallet"),
    "behavioral": ("minimal", "behavioral"),
    "centrality": ("minimal", "centrality"),
    "graph_metrics": ("minimal", "graph_metrics"),
    "structural_economic": ("minimal", "structural", "economic"),
    "structural_temporal": ("minimal", "structural", "temporal"),
    "rich": None,
}

NODE_FEATURE_MODES = tuple(FEATURE_CONFIGURATIONS)


def selected_feature_groups(mode: str) -> tuple[str, ...]:
    """Restituisce le famiglie incluse in una configurazione."""
    if mode not in FEATURE_CONFIGURATIONS:
        available = ", ".join(NODE_FEATURE_MODES)
        raise ValueError(
            f"modalità node-features non valida: {mode}. "
            f"Valori disponibili: {available}"
        )
    return FEATURE_CONFIGURATIONS[mode] or tuple(FEATURE_GROUPS)


def select_node_features(all_features: list[str], mode: str) -> list[str]:
    """Seleziona le colonne nodali usate dall'encoder.

    L'ordine segue quello delle famiglie e ogni feature viene inserita una sola
    volta. Le colonne non disponibili per il ``graph_mode`` corrente vengono
    ignorate; se nessuna colonna della configurazione è disponibile, l'errore
    segnala che la configurazione non è compatibile con il grafo richiesto.
    """
    # ``rich`` è volutamente aperta: include anche eventuali nuove feature
    # aggiunte alla v1 senza richiedere una modifica immediata di questo file.
    if mode == "rich":
        return list(all_features)

    groups = selected_feature_groups(mode)
    available = set(all_features)
    selected: list[str] = []
    for group in groups:
        for feature in FEATURE_GROUPS[group]:
            if feature in available and feature not in selected:
                selected.append(feature)
    if not selected:
        raise ValueError(
            f"nessuna feature disponibile per la modalità '{mode}'"
        )
    return selected
