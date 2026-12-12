"""Assemblaggio di flussi, feature e archi in GraphData."""

from __future__ import annotations

import pandas as pd
import torch

from ..data import GraphData
from .feature_config import feature_names_for_mode
from .negative_sampling import _sample_negative_edges
from .propagation import _build_propagation_matrix
from .scaling import _standardize

def build_graph_data(
    flows: pd.DataFrame,
    address_features: pd.DataFrame,
    seed: int = 42,
    graph_mode: str = "address",
    matrix_format: str = "sparse",
) -> GraphData:
    """Costruisce GraphData v1 usando feature SQL dello stesso campione."""

    # Controllo flows
    required_flow_columns = {"from_address", "to_address", "flow_amount", "time"}
    missing = required_flow_columns - set(flows.columns)
    if missing:
        raise ValueError(f"colonne mancanti nei flussi: {', '.join(sorted(missing))}")
    if flows.empty:
        raise ValueError("nessun flusso utilizzabile")
    if address_features is None or address_features.empty:
        raise ValueError(
            "mancano le feature scoped degli indirizzi: verificare "
            "address_feature_summary_for_transactions"
        )

    # Controllo address features
    required_scoped_columns = {
        "address", "received_output_count", "spent_output_count",
        "coinbase_received_count", "coinbase_received_amount",
        "unspent_output_count", "total_received", "total_sent", "net_flow",
        "estimated_balance", "first_seen", "last_seen", "active_span",
        "activity_count", "active_days",
    }
    missing_scoped_columns = required_scoped_columns - set(address_features.columns)
    if missing_scoped_columns:
        raise ValueError("colonne mancanti nelle feature scoped: " + ", ".join(sorted(missing_scoped_columns)))

    # Queste feature arrivano dalla funzione SQL parametrica e sono già limitate agli stessi transaction_id del campione.
    scoped = address_features.copy()
    scoped["address"] = scoped["address"].astype(str)

    # I flussi coinbase vengono usati per le feature SQL, ma non sono archi address → address e quindi vengono esclusi dalla costruzione del grafo.
    # converte flow_amount in numerico
    # converte time in numerico
    flows = flows.dropna(subset=["from_address", "to_address"]).copy()
    if flows.empty:
        raise ValueError("il campione contiene solo flussi coinbase o indirizzi non risolti")
    flows["flow_amount"] = pd.to_numeric(flows["flow_amount"], errors="coerce").fillna(0.0)
    flows["time"] = pd.to_numeric(flows["time"], errors="coerce").fillna(0.0)

    # Unisce tutti i from e to, con unique elimina i duplicati.
    # Aggiunge anche gli indirizzi presenti nelle feature SQL: in questo modo
    # un destinatario coinbase, che non ha un from_address, resta nel grafo
    # come nodo isolato e può essere riconosciuto dal modello.
    flow_addresses = pd.concat(
        [flows["from_address"], flows["to_address"]], ignore_index=True
    )
    addresses = pd.unique(
        pd.concat([flow_addresses, scoped["address"]], ignore_index=True)
    ).astype(str).tolist()
    node_to_id = {address: index for index, address in enumerate(addresses)}
    num_nodes = len(addresses)

    # Accumulo i pesi degli archi in un dizionario. La matrice viene costruita
    # solo dopo: così la modalità sparse non alloca una matrice N x N.
    pair_weights: dict[tuple[int, int], float] = {}
    positive_pairs: set[tuple[int, int]] = set()
    for row in flows.itertuples(index=False):
        source = node_to_id[str(row.from_address)]
        target = node_to_id[str(row.to_address)]
        # In wallet mode one row can represent molte transazioni dello stesso
        # wallet-pair. Manteniamo quel peso invece di contarlo come un solo
        # evento, così il grafo conserva la frequenza reale dei trasferimenti.
        pair = (source, target)
        pair_weights[pair] = pair_weights.get(pair, 0.0) + float(
            getattr(row, "transaction_count", 1.0)
        )
        positive_pairs.add((source, target))

    # Calcolo le feature strutturali ed economiche direttamente dagli archi
    # address → address del campione. Non uso la vista globale degli indirizzi:
    # in questo modo una prova sulle prime N transazioni non vede dati futuri.

    # Calcola il numero di flussi in uscita e in entrata raggruppando per indirizzo
    degree_column = "transaction_count" if "transaction_count" in flows else "to_address"
    degree_aggregation = "sum" if degree_column == "transaction_count" else "size"
    outgoing = flows.groupby("from_address").agg(
        outgoing_degree=(degree_column, degree_aggregation),
        outgoing_counterparties=("to_address", "nunique"),
        total_sent=("flow_amount", "sum"),
    )
    incoming = flows.groupby("to_address").agg(
        incoming_degree=(degree_column, degree_aggregation),
        incoming_counterparties=("from_address", "nunique"),
        total_received=("flow_amount", "sum"),
    )

    node_features = pd.DataFrame({"address": addresses})
    # reset_index() per riportarlo a una normale colonna
    # unisce le colonne di node_features con outgoing
    node_features = node_features.merge(
        outgoing.reset_index().rename(columns={"from_address": "address"}),
        on="address", how="left",
    )

    # unisce le colonne con incoming
    node_features = node_features.merge(
        incoming.reset_index().rename(columns={"to_address": "address"}),
        on="address", how="left",
    )

    # unisce le info strutturali con quelle economiche / temporali provenienti da SQL
    overlapping = [
        "received_output_count", "coinbase_received_count",
        "coinbase_received_amount", "spent_output_count", "unspent_output_count",
        "total_received", "total_sent", "net_flow", "estimated_balance",
        "first_seen", "last_seen", "active_span", "activity_count", "active_days",
    ]
    node_features = node_features.drop(
        columns=[column for column in overlapping if column in node_features],
        errors="ignore",
    ).merge(scoped, on="address", how="left")

    # Controllo che tutte le feature esistano e siano numeriche
    feature_names = feature_names_for_mode(graph_mode)
    for column in feature_names:
        if column not in node_features:
            node_features[column] = 0.0
        node_features[column] = pd.to_numeric(
            node_features[column], errors="coerce"
        ).fillna(0.0)

    # converte e sostituisce    
    for column in ("first_seen", "last_seen", "activity_count", "active_days"):
        node_features[column] = pd.to_numeric(
            node_features[column], errors="coerce"
        ).fillna(0.0)

    # Calcolo il timestamp minimo e il timestamp massimo, divido poi per il numero di secondi in un giorno
    # Calcolo per quanto tempo è rimasto attivo
    start_time = float(flows["time"].min())
    node_features["first_seen_days"] = (
        node_features["first_seen"] - start_time
    ).clip(lower=0.0) / 86400.0
    node_features["last_seen_days"] = (
        node_features["last_seen"] - start_time
    ).clip(lower=0.0) / 86400.0
    node_features["active_span_days"] = node_features["active_span"].clip(lower=0.0) / 86400.0

    # Separa i nodi che hanno ricevuto ricompense coinbase. La maschera viene
    # salvata in GraphData e usata da run.py per creare il cluster dedicato.
    coinbase_nodes = torch.tensor(
        node_features["coinbase_received_count"].to_numpy() > 0,
        dtype=torch.bool,
    )

    # seleziona le feature
    raw_features = node_features[feature_names].copy()
    role_features, standardized = _standardize(raw_features)

    # P[dest, source]: propagazione GCN con self-loop e normalizzazione per riga.
    P = _build_propagation_matrix(pair_weights, num_nodes, matrix_format)

    # Gli archi positivi rappresentano relazioni osservate; i negativi sono coppie non osservate usate dal graph autoencoder.
    positive_edges = torch.tensor(
        sorted(positive_pairs), dtype=torch.long
    ).T.contiguous()
    positive_edge_weights = torch.tensor(
        [pair_weights[pair] for pair in sorted(positive_pairs)],
        dtype=torch.float32,
    )
    negative_edges = _sample_negative_edges(
        num_nodes, positive_pairs, positive_edges.shape[1], seed
    )
    labels = torch.cat([
        torch.ones(positive_edges.shape[1]),
        torch.zeros(negative_edges.shape[1]),
    ])

    return GraphData(
        node_names=addresses,
        feature_names=feature_names,
        X=torch.tensor(standardized.to_numpy(), dtype=torch.float32),
        P=P,
        positive_edges=positive_edges,
        negative_edges=negative_edges,
        labels=labels,
        role_features=torch.tensor(role_features.to_numpy(), dtype=torch.float32),
        coinbase_nodes=coinbase_nodes,
        positive_edge_weights=positive_edge_weights,
    )

