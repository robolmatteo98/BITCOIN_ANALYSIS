"""Aggregazione dei DataFrame address in un grafo wallet."""

from __future__ import annotations

import pandas as pd
import networkx as nx

from .common import *  # noqa: F401,F403
from .derived_features import _read_graph_metrics
from .feature_schema import ADDRESS_TO_WALLET_AGGREGATIONS

def aggregate_wallet_graph_inputs(
    flows: pd.DataFrame,
    address_features: pd.DataFrame,
    split: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggrega flussi e feature address in un grafo wallet -> wallet.

    La funzione mantiene separati tre passaggi: risoluzione del mapping, aggregazione dei flussi e aggregazione delle feature. 
    I trasferimenti interni vengono esclusi dagli archi, ma diventano feature del wallet.
    """

    # Nella modalità normale il report analysis contiene il mapping esteso
    # all'intero campione, mentre history contiene soltanto il prefisso
    # storico. Il percorso radice viene mantenuto come fallback per i report
    # prodotti dalla versione precedente della pipeline.
    mapping_candidates = []
    if split is not None:
        mapping_candidates.append(WALLET_REPORTS_ROOT / split / "address_to_wallet.csv")
    mapping_candidates.extend(
        [
            WALLET_REPORTS_ROOT / "analysis" / "address_to_wallet.csv",
            WALLET_REPORTS_ROOT / "address_to_wallet.csv",
        ]
    )
    mapping_path = next(
        (path for path in mapping_candidates if path.exists()),
        None,
    )
    if mapping_path is None:
        expected = ", ".join(str(path) for path in mapping_candidates)
        raise FileNotFoundError(f"manca il mapping wallet; percorsi verificati: {expected}")

    # csv = address, wallet_id
    mapping = pd.read_csv(mapping_path)
    mapping["address"] = mapping["address"].astype(str)
    mapping["wallet_id"] = pd.to_numeric(mapping["wallet_id"], errors="coerce")

    # toglie tutti i record dove wallet_id manca
    mapping = mapping.dropna(subset=["wallet_id"])

    # crea una struttura dove la chiave è l'indirizzo e il valore è il wallet.
    address_to_wallet = {
        row.address: f"wallet_{int(row.wallet_id)}"
        for row in mapping.itertuples(index=False)
    }

    # associa un indirizzo a un wallet, se non esiste, associa un singleton
    def wallet_for(address: object) -> str | None:
        if pd.isna(address):
            return None
        address = str(address)
        return address_to_wallet.get(address, f"wallet_singleton_{address}")

    # flows = SELECT from_address, to_address, flow_amount, time, transaction_id, is_coinbase
    # modifichiamo il from addess e il to address con l'id del wallet
    wallet_flows = flows.copy()
    wallet_flows["source_address"] = wallet_flows["from_address"].astype("string")
    wallet_flows["target_address"] = wallet_flows["to_address"].astype("string")
    wallet_flows["from_address"] = wallet_flows["from_address"].map(wallet_for)
    wallet_flows["to_address"] = wallet_flows["to_address"].map(wallet_for)

    # from_address e to_address avranno i valori dei wallet dove presenti
    wallet_flows = wallet_flows.dropna(subset=["from_address", "to_address"])

    # Prima sommiamo gli output della stessa transazione e coppia wallet.
    # Questo evita di moltiplicare artificialmente l'importo quando una transazione contiene più input appartenenti allo stesso wallet.
    transaction_group = [
        "transaction_id", "from_address", "to_address",
        "source_address", "target_address",
    ]
    transaction_aggregation = {"flow_amount": "sum"}
    if "time" in wallet_flows.columns:
        transaction_aggregation["time"] = "min"
    if "is_coinbase" in wallet_flows.columns:
        transaction_aggregation["is_coinbase"] = "max"

    # raggruppo per transaction_group
    wallet_flows = wallet_flows.groupby(
        transaction_group, as_index=False, dropna=False
    ).agg(transaction_aggregation)

    # Gli archi interni descrivono attività del wallet, non relazioni tra wallet. 
    # Li misuriamo prima di rimuoverli dal grafo esterno.
    # TODO: capire cosa misuriamo
    internal_flows = wallet_flows[wallet_flows["from_address"] == wallet_flows["to_address"]].copy()
    external_flows = wallet_flows[wallet_flows["from_address"] != wallet_flows["to_address"]].copy()

    # Numero di transazioni distinte a cui ogni wallet partecipa.
    transaction_participants = pd.concat(
        [
            wallet_flows[["transaction_id", "from_address"]].rename(
                columns={"from_address": "address"}
            ),
            wallet_flows[["transaction_id", "to_address"]].rename(
                columns={"to_address": "address"}
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()
    wallet_transaction_counts = transaction_participants.groupby("address")[
        "transaction_id"
    ].nunique()

    # Ora accorpiamo tutte le transazioni dello stesso wallet-pair.
    # flow amount = somma tutti gli importi
    # transaction_id = viene rinominata transaction_count e conta quante transazioni distinte esistono
    # time = conserva data / ora più vecchia
    # is_coinbase = true se almeno una transazione è coinbase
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

    # cerca il wallet corrispondente
    scoped["wallet_node"] = scoped["address"].map(wallet_for)

    # elimina i record che non hanno un wallet_node
    scoped = scoped.dropna(subset=["wallet_node"])

    # Aggrega solo le feature address esplicitamente previste dallo schema.
    missing = set(ADDRESS_TO_WALLET_AGGREGATIONS) - set(scoped.columns)
    if missing:
        raise ValueError("colonne mancanti nelle feature address per l'aggregazione wallet: " + ", ".join(sorted(missing)))
    
    aggregate_spec = dict(ADDRESS_TO_WALLET_AGGREGATIONS)
    
    for column in aggregate_spec:
        scoped[column] = pd.to_numeric(scoped[column], errors="coerce")

    wallet_features = scoped.groupby("wallet_node", as_index=False).agg(aggregate_spec)
    wallet_features = wallet_features.rename(columns={"wallet_node": "address"})

    # Le metriche del grafo vengono calcolate direttamente sul grafo wallet;
    # non vengono prima aggregate dalle metriche dei singoli address.
    wallet_metrics = _read_graph_metrics(split).rename(columns={"node": "address"})
    wallet_metrics["address"] = wallet_metrics["address"].astype(str)
    wallet_features = wallet_features.merge(wallet_metrics, on="address", how="left")

    # La durata di attività del wallet è la durata dell'unione temporale dei
    # suoi address, non la somma delle durate dei singoli address.
    if {"first_seen", "last_seen"}.issubset(wallet_features.columns):
        wallet_features["active_span"] = (wallet_features["last_seen"] - wallet_features["first_seen"]).clip(lower=0.0)

    # La dimensione viene calcolata sugli address effettivamente presenti nel campione.
    # Così anche i singleton creati come fallback vengono contati.
    mapping_confidence = mapping[["address", "wallet_id"]].copy()
    if "confidence" in mapping:
        mapping_confidence["confidence"] = pd.to_numeric(mapping["confidence"], errors="coerce").fillna(0.0)
    else:
        mapping_confidence["confidence"] = 1.0
    mapping_confidence["wallet_node"] = mapping_confidence["wallet_id"].map(lambda value: f"wallet_{int(value)}")
    scoped = scoped.merge(
        mapping_confidence[["address", "confidence"]],
        on="address", how="left",
    )
    scoped["confidence"] = scoped["confidence"].fillna(0.0)

    wallet_sizes = scoped.groupby("wallet_node")["address"].nunique()
    wallet_confidences = scoped.groupby("wallet_node")["confidence"].mean()

    # indica quanti address sono presenti nel campione per quel wallet
    wallet_features["wallet_cluster_size"] = wallet_features["address"].map(wallet_sizes).fillna(1.0)
    
    # indica la confidenza media dell'associazione address-wallet
    wallet_features["wallet_confidence"] = wallet_features["address"].map(wallet_confidences).fillna(0.0)
    
    # vale 1 se il wallet contiene un solo address, altrimenti = 0
    wallet_features["wallet_is_singleton"] = (wallet_features["wallet_cluster_size"] == 1).astype(float)
    wallet_features["wallet_transaction_count"] = (
        wallet_features["address"].map(wallet_transaction_counts).fillna(0.0)
    )

    # Le feature interne vengono aggiunte dopo l'aggregazione address-level.
    # Un wallet senza trasferimenti interni riceve zero esplicito.
    if internal_flows.empty:
        internal_features = pd.DataFrame(columns=["address", "wallet_internal_transaction_count", "wallet_internal_amount"])
    else:
        internal_features = internal_flows.groupby(
            "from_address", as_index=False
        ).agg(
            wallet_internal_transaction_count=("transaction_id", "nunique"),
            wallet_internal_amount=("flow_amount", "sum"),
        ).rename(columns={"from_address": "address"})

    # unisce ad ogni wallet il numero di transazioni interne e l'importo totale dei flussi
    wallet_features = wallet_features.merge(internal_features, on="address", how="left")
    
    # vengono mantenuti tutti i flussi, anceh quelli senza flussi interni e i wallet senza transazioni ricevono 0
    wallet_features["wallet_internal_transaction_count"] = wallet_features["wallet_internal_transaction_count"].fillna(0.0)
    wallet_features["wallet_internal_amount"] = wallet_features["wallet_internal_amount"].fillna(0.0)
    
    total_transactions = wallet_features["wallet_transaction_count"].where(
        wallet_features["wallet_transaction_count"] > 0
    )

    # wallet_internal_transaction_count / wallet_transaction_count
    wallet_features["wallet_internal_activity_ratio"] = (
        wallet_features["wallet_internal_transaction_count"]
        .div(total_transactions)
        .fillna(0.0)
        .clip(upper=1.0)
    )

    # Struttura del sottografo address interno a ciascun wallet, calcolata
    # esclusivamente sulla finestra temporale corrente.
    address_sets = scoped.groupby("wallet_node")["address"].apply(set)
    internal_structure_rows = []
    for wallet_node, addresses in address_sets.items():
        graph = nx.DiGraph()
        graph.add_nodes_from(addresses)
        wallet_internal = internal_flows[internal_flows["from_address"] == wallet_node]
        for row in wallet_internal.itertuples(index=False):
            source = getattr(row, "source_address", None)
            target = getattr(row, "target_address", None)
            if pd.isna(source) or pd.isna(target):
                continue
            graph.add_edge(str(source), str(target))
        components = list(nx.weakly_connected_components(graph))
        internal_structure_rows.append({
            "address": wallet_node,
            "wallet_internal_active_address_count": int(
                sum(1 for node in graph if graph.degree(node) > 0)
            ),
            "wallet_internal_edge_count": int(graph.number_of_edges()),
            "wallet_internal_density": float(nx.density(graph)),
            "wallet_internal_component_count": int(len(components)),
            "wallet_internal_largest_component_fraction": float(
                max((len(component) for component in components), default=0)
                / max(graph.number_of_nodes(), 1)
            ),
            "wallet_internal_reciprocal_edge_ratio": float(
                nx.reciprocity(graph) or 0.0
            ) if graph.number_of_edges() else 0.0,
        })
    internal_structure = pd.DataFrame(internal_structure_rows)
    wallet_features = wallet_features.merge(internal_structure, on="address", how="left")
    internal_columns = [
        "wallet_internal_active_address_count", "wallet_internal_edge_count",
        "wallet_internal_density", "wallet_internal_component_count",
        "wallet_internal_largest_component_fraction",
        "wallet_internal_reciprocal_edge_ratio",
    ]
    wallet_features[internal_columns] = wallet_features[internal_columns].fillna(0.0)
    return wallet_flows, wallet_features

