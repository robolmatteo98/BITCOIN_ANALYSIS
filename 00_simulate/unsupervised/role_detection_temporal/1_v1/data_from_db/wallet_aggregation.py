"""Aggregazione dei DataFrame address in un grafo wallet."""

from __future__ import annotations

import pandas as pd

from .common import *  # noqa: F401,F403
from .derived_features import _read_graph_metrics

def aggregate_wallet_graph_inputs(
    flows: pd.DataFrame,
    address_features: pd.DataFrame,
    split: str = "analysis",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggrega flussi e feature address in un grafo wallet -> wallet.

    La funzione mantiene separati tre passaggi: risoluzione del mapping,
    aggregazione dei flussi e aggregazione delle feature. I trasferimenti
    interni vengono esclusi dagli archi, ma diventano feature del wallet.
    """
    mapping_path = WALLET_REPORTS_ROOT / split / "address_to_wallet.csv"
    if not mapping_path.exists():
        raise FileNotFoundError(f"manca il mapping wallet: {mapping_path}")

    mapping = pd.read_csv(mapping_path)
    mapping["address"] = mapping["address"].astype(str)
    mapping["wallet_id"] = pd.to_numeric(mapping["wallet_id"], errors="coerce")
    mapping = mapping.dropna(subset=["wallet_id"])
    address_to_wallet = {
        row.address: f"wallet_{int(row.wallet_id)}"
        for row in mapping.itertuples(index=False)
    }

    def wallet_for(address: object) -> str | None:
        if pd.isna(address):
            return None
        address = str(address)
        # Unmapped address: singleton per address, così il nodo resta distinto.
        return address_to_wallet.get(address, f"wallet_singleton_{address}")

    wallet_flows = flows.copy()
    wallet_flows["from_address"] = wallet_flows["from_address"].map(wallet_for)
    wallet_flows["to_address"] = wallet_flows["to_address"].map(wallet_for)
    wallet_flows = wallet_flows.dropna(subset=["from_address", "to_address"])

    # Prima sommiamo gli output della stessa transazione e coppia wallet.
    # Questo evita di moltiplicare artificialmente l'importo quando una
    # transazione contiene più input appartenenti allo stesso wallet.
    transaction_group = ["transaction_id", "from_address", "to_address"]
    transaction_aggregation = {"flow_amount": "sum"}
    if "time" in wallet_flows.columns:
        transaction_aggregation["time"] = "min"
    if "is_coinbase" in wallet_flows.columns:
        transaction_aggregation["is_coinbase"] = "max"
    wallet_flows = wallet_flows.groupby(
        transaction_group, as_index=False, dropna=False
    ).agg(transaction_aggregation)

    # Gli archi interni descrivono attività del wallet, non relazioni tra
    # wallet. Li misuriamo prima di rimuoverli dal grafo esterno.
    internal_mask = wallet_flows["from_address"] == wallet_flows["to_address"]
    internal_flows = wallet_flows[internal_mask].copy()
    external_flows = wallet_flows[~internal_mask].copy()

    # Ora accorpiamo tutte le transazioni dello stesso wallet-pair.
    pair_aggregation = {"flow_amount": "sum"}
    if "transaction_id" in external_flows.columns:
        pair_aggregation["transaction_id"] = "nunique"
    if "time" in external_flows.columns:
        pair_aggregation["time"] = "min"
    if "is_coinbase" in external_flows.columns:
        pair_aggregation["is_coinbase"] = "max"
    wallet_flows = external_flows.groupby(
        ["from_address", "to_address"], as_index=False, dropna=False
    ).agg(pair_aggregation)
    if "transaction_id" in wallet_flows.columns:
        wallet_flows = wallet_flows.rename(columns={"transaction_id": "transaction_count"})

    # Le feature SQL sono address-level. Per ogni wallet sommiamo conteggi e
    # importi, prendiamo min/max per il periodo di attività e la media per le
    # misure già normalizzate o condivise dal wallet.
    scoped = address_features.copy()
    scoped["address"] = scoped["address"].astype(str)
    scoped["wallet_node"] = scoped["address"].map(wallet_for)
    scoped = scoped.dropna(subset=["wallet_node"])

    sum_columns = {
        "received_output_count", "coinbase_received_count",
        "coinbase_received_amount", "spent_output_count", "unspent_output_count",
        "total_received", "total_sent", "net_flow", "estimated_balance",
        "activity_count", "active_days",
        "coinjoin_score_sum", "coinjoin_candidate_count",
    }
    min_columns = {"first_seen"}
    max_columns = {"last_seen"}
    ignored_columns = {
        "address", "wallet_node", "wallet_id",
        "wallet_cluster_size", "wallet_confidence", "wallet_is_singleton",
        "wallet_internal_transaction_count", "wallet_internal_amount",
        "wallet_internal_activity_ratio",
    }
    numeric_columns = [
        column for column in scoped.columns
        if column not in ignored_columns
    ]

    aggregate_spec = {}
    for column in numeric_columns:
        scoped[column] = pd.to_numeric(scoped[column], errors="coerce")
        if column in sum_columns:
            aggregate_spec[column] = "sum"
        elif column in min_columns:
            aggregate_spec[column] = "min"
        elif column in max_columns:
            aggregate_spec[column] = "max"
        else:
            aggregate_spec[column] = "mean"

    wallet_features = scoped.groupby("wallet_node", as_index=False).agg(aggregate_spec)
    wallet_features = wallet_features.rename(columns={"wallet_node": "address"})

    # Se il preprocessing è stato eseguito sul grafo wallet, preferiamo le
    # metriche wallet-level rispetto alla media/somma delle metriche address.
    wallet_metrics = _read_graph_metrics(split).rename(columns={"node": "address"})
    wallet_metrics["address"] = wallet_metrics["address"].astype(str)
    wallet_features = wallet_features.merge(
        wallet_metrics, on="address", how="left", suffixes=("", "_wallet")
    )
    for feature in GRAPH_METRIC_COLUMNS:
        wallet_feature = f"{feature}_wallet"
        if wallet_feature in wallet_features:
            available = wallet_features[wallet_feature].notna()
            wallet_features.loc[available, feature] = wallet_features.loc[
                available, wallet_feature
            ]
            wallet_features = wallet_features.drop(columns=[wallet_feature])

    # La durata di attività del wallet è la durata dell'unione temporale dei
    # suoi address, non la somma delle durate dei singoli address.
    if {"first_seen", "last_seen"}.issubset(wallet_features.columns):
        wallet_features["active_span"] = (
            wallet_features["last_seen"] - wallet_features["first_seen"]
        ).clip(lower=0.0)

    # La dimensione viene calcolata sugli address effettivamente presenti nel
    # campione. Così anche i singleton creati come fallback vengono contati.
    mapping_confidence = mapping[["address", "wallet_id"]].copy()
    if "confidence" in mapping:
        mapping_confidence["confidence"] = pd.to_numeric(
            mapping["confidence"], errors="coerce"
        ).fillna(0.0)
    else:
        mapping_confidence["confidence"] = 1.0
    mapping_confidence["wallet_node"] = mapping_confidence["wallet_id"].map(
        lambda value: f"wallet_{int(value)}"
    )
    scoped = scoped.merge(
        mapping_confidence[["address", "confidence"]],
        on="address", how="left",
    )
    scoped["confidence"] = scoped["confidence"].fillna(0.0)
    wallet_sizes = scoped.groupby("wallet_node")["address"].nunique()
    wallet_confidences = scoped.groupby("wallet_node")["confidence"].mean()
    wallet_features["wallet_cluster_size"] = wallet_features["address"].map(wallet_sizes).fillna(1.0)
    wallet_features["wallet_confidence"] = wallet_features["address"].map(wallet_confidences).fillna(0.0)
    wallet_features["wallet_is_singleton"] = (
        wallet_features["wallet_cluster_size"] == 1
    ).astype(float)

    # Le feature interne vengono aggiunte dopo l'aggregazione address-level.
    # Un wallet senza trasferimenti interni riceve zero esplicito.
    if internal_flows.empty:
        internal_features = pd.DataFrame(
            columns=["address", "wallet_internal_transaction_count", "wallet_internal_amount"]
        )
    else:
        internal_features = internal_flows.groupby(
            "from_address", as_index=False
        ).agg(
            wallet_internal_transaction_count=("transaction_id", "nunique"),
            wallet_internal_amount=("flow_amount", "sum"),
        ).rename(columns={"from_address": "address"})
    wallet_features = wallet_features.merge(internal_features, on="address", how="left")
    wallet_features["wallet_internal_transaction_count"] = wallet_features[
        "wallet_internal_transaction_count"
    ].fillna(0.0)
    wallet_features["wallet_internal_amount"] = wallet_features[
        "wallet_internal_amount"
    ].fillna(0.0)
    activity_total = wallet_features.get("activity_count", pd.Series(0.0, index=wallet_features.index))
    wallet_features["wallet_internal_activity_ratio"] = (
        wallet_features["wallet_internal_transaction_count"]
        / activity_total.clip(lower=1.0)
    )
    return wallet_flows, wallet_features
