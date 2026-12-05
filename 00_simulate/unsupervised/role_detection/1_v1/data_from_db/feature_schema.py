"""Schema delle feature per il passaggio address -> wallet."""

from __future__ import annotations

from .common import GRAPH_METRIC_COLUMNS


# Feature calcolate a livello address e aggregabili per costruire un wallet.
# Le metriche del grafo non sono incluse: devono essere calcolate direttamente
# sul grafo wallet e aggiunte dopo l'aggregazione.
ADDRESS_TO_WALLET_AGGREGATIONS = {
    "received_output_count": "sum",
    "coinbase_received_count": "sum",
    "coinbase_received_amount": "sum",
    "spent_output_count": "sum",
    "unspent_output_count": "sum",
    "total_received": "sum",
    "total_sent": "sum",
    "net_flow": "sum",
    "estimated_balance": "sum",
    "activity_count": "sum",
    "active_days": "sum",
    "coinjoin_score_sum": "sum",
    "coinjoin_candidate_count": "sum",
    "first_seen": "min",
    "last_seen": "max",
    "coinjoin_score_avg": "mean",
    "geolocation_utc_offset": "mean",
    "geolocation_activity_score": "mean",
}

# Le stesse metriche hanno nomi uguali, ma il loro significato dipende dal
# report: nel primo caso sono calcolate sul grafo address, nel secondo sul
# grafo wallet. Non vanno mai aggregate per cambiare granularità.
ADDRESS_GRAPH_FEATURES = tuple(GRAPH_METRIC_COLUMNS)
WALLET_GRAPH_FEATURES = tuple(GRAPH_METRIC_COLUMNS)

WALLET_ONLY_FEATURES = (
    "wallet_transaction_count",
    "wallet_cluster_size",
    "wallet_confidence",
    "wallet_is_singleton",
    "wallet_internal_transaction_count",
    "wallet_internal_amount",
    "wallet_internal_activity_ratio",
)
