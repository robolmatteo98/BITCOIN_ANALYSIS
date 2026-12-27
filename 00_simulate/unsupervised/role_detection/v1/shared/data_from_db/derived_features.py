"""Feature derivate e arricchimenti esterni del dataset."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .common import *  # noqa: F401,F403
from .common import _derived_file

def _read_graph_metrics(split: str | None = None) -> pd.DataFrame:
    """Legge le metriche HITS/community/UTXO/motif per il livello disponibile."""

    split_dir = GRAPH_METRICS_REPORTS_ROOT / (split or "analysis")

    result = pd.DataFrame(columns=["node"])

    for filename, features in GRAPH_METRICS_BY_FILE.items():
        path = split_dir / filename

        if not path.exists():
            continue

        values = pd.read_csv(path)

        if "node" not in values:
            continue

        selected = values[["node"]].copy()
        selected["node"] = selected["node"].astype(str)

        # seleziona tutte le features che ci sono nel file
        for feature in features:
            if feature not in values:
                continue

            selected[feature] = pd.to_numeric(values[feature], errors="coerce").fillna(0.0)

        # fa un merge con tutte le altre
        result = result.merge(selected, on="node", how="outer")

    for feature in GRAPH_METRIC_COLUMNS:
        if feature not in result:
            result[feature] = 0.0
        result[feature] = pd.to_numeric(result[feature], errors="coerce").fillna(0.0)
    
    # restituisce node + tutte le features
    return result[["node", *GRAPH_METRIC_COLUMNS]]


def _attach_graph_metrics(
    frame: pd.DataFrame,
    key: str,
    split: str | None,
) -> pd.DataFrame:
    """Aggiunge metriche esterne; l'ID community non viene mai usato."""
    metrics = _read_graph_metrics(split).rename(columns={"node": key})
    metrics[key] = metrics[key].astype(str)
    enriched = frame.copy()
    enriched[key] = enriched[key].astype(str)
    return enriched.merge(metrics, on=key, how="left")

def _attach_derived_features(
    flows: pd.DataFrame,
    address_features: pd.DataFrame,
    split: str | None = None,
    include_wallet_features: bool = True,
    reports_root: Path = REPORTS_ROOT,
) -> pd.DataFrame:
    """Unisce feature SQL e preprocessing esterni agli address del campione.

    Il grafo v1 resta a livello address. Per questo il PageRank calcolato sui
    wallet viene riportato a ogni address tramite il mapping address -> wallet.
    L'id del wallet non viene usato come numero: è un identificativo nominale,
    non una misura ordinabile. Usiamo invece dimensione/confidenza del cluster.
    """
    coinjoin_path = _derived_file(reports_root, "coinjoin", "coinjoin_scores.csv", split)
    geolocation_path = _derived_file(reports_root, "geolocation", "address_geolocation.csv", split)
    coinjoin_paths = [coinjoin_path]
    geolocation_paths = [geolocation_path]
    if split is None and not coinjoin_path.exists():
        split_coinjoin_paths = [
            _derived_file(reports_root, "coinjoin", "coinjoin_scores.csv", part)
            for part in ("history", "analysis")
        ]
        analysis_coinjoin = split_coinjoin_paths[1]
        coinjoin_paths = (
            [analysis_coinjoin]
            if analysis_coinjoin.exists()
            else [path for path in split_coinjoin_paths if path.exists()]
        )
    if split is None and not geolocation_path.exists():
        split_geolocation_paths = [
            _derived_file(reports_root, "geolocation", "address_geolocation.csv", part)
            for part in ("history", "analysis")
        ]
        geolocation_paths = [path for path in split_geolocation_paths if path.exists()]
    missing = [
        str(path)
        for path in (*coinjoin_paths, *geolocation_paths)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("mancano i file di preprocessing richiesti: " + ", ".join(missing))

    enriched = address_features.copy()
    enriched["address"] = enriched["address"].astype(str)

    # Il CoinJoin è calcolato per transazione: lo riportiamo sugli address
    # coinvolti nei flussi e poi lo aggreghiamo per address.
    coinjoin = pd.concat([pd.read_csv(path) for path in coinjoin_paths], ignore_index=True)
    coinjoin["transaction_id"] = pd.to_numeric(coinjoin["transaction_id"], errors="coerce")
    coinjoin = coinjoin.dropna(subset=["transaction_id"])
    coinjoin["transaction_id"] = coinjoin["transaction_id"].astype(int)
    coinjoin["coinjoin_score"] = pd.to_numeric(coinjoin["coinjoin_score"], errors="coerce").fillna(0.0)
    coinjoin["candidate"] = (coinjoin["candidate"].astype(str).str.lower() == "true")

    flow_addresses = pd.concat(
        [
            flows[["transaction_id", "from_address"]].rename(columns={"from_address": "address"}),
            flows[["transaction_id", "to_address"]].rename(columns={"to_address": "address"}),
        ],
        ignore_index=True,
    ).dropna(subset=["address"])
    flow_addresses["address"] = flow_addresses["address"].astype(str)
    address_coinjoin = flow_addresses.merge(
        coinjoin[["transaction_id", "coinjoin_score", "candidate"]],
        on="transaction_id", how="inner",
    )
    if address_coinjoin.empty:
        coinjoin_features = pd.DataFrame(
            columns=[
                "address", "coinjoin_score_sum", "coinjoin_score_avg",
                "coinjoin_candidate_count",
            ]
        )
    else:
        coinjoin_features = address_coinjoin.groupby("address", as_index=False).agg(
            coinjoin_score_sum=("coinjoin_score", "sum"),
            coinjoin_score_avg=("coinjoin_score", "mean"),
            coinjoin_candidate_count=("candidate", "sum"),
        )

    # La geolocation è già calcolata per address; manteniamo solo le colonne
    # numeriche utilizzabili dall'encoder.
    geolocation = pd.concat([pd.read_csv(path) for path in geolocation_paths], ignore_index=True)
    geolocation_features = geolocation[["address", "estimated_utc_offset", "activity_score"]].copy()
    geolocation_features["address"] = geolocation_features["address"].astype(str)
    geolocation_features = geolocation_features.groupby("address", as_index=False).mean(numeric_only=True)
    geolocation_features = geolocation_features.rename(
        columns={
            "estimated_utc_offset": "geolocation_utc_offset",
            "activity_score": "geolocation_activity_score",
        }
    )

    enriched_with_derived = (
        enriched
        .merge(coinjoin_features, on="address", how="left")
        .merge(geolocation_features, on="address", how="left")
    )
    enriched_with_derived = _attach_graph_metrics(enriched_with_derived, "address", split)
    metric_defaults = {feature: 0.0 for feature in GRAPH_METRIC_COLUMNS}

    # Struttura interna address-level: consideriamo esclusivamente i flussi
    # tra address assegnati allo stesso wallet nel contesto temporale corrente.
    # Le misure sono quindi un'ablation esplicita e non riusano il grado del
    # grafo address completo.
    address_internal_defaults = {
        "address_internal_in_degree": 0.0,
        "address_internal_out_degree": 0.0,
        "address_internal_in_amount": 0.0,
        "address_internal_out_amount": 0.0,
        "address_internal_activity_ratio": 0.0,
    }

    if not include_wallet_features:
        return enriched_with_derived.fillna(
            {
                "coinjoin_score_sum": 0.0,
                "coinjoin_score_avg": 0.0,
                "coinjoin_candidate_count": 0.0,
                "geolocation_utc_offset": 0.0,
                "geolocation_activity_score": 0.0,
                **metric_defaults,
                **address_internal_defaults,
            }
        )

    # Il wallet clustering fornisce un mapping per split. Oltre alla confidenza
    # del mapping, calcoliamo la dimensione del wallet: è una caratteristica
    # numerica interpretabile e non dipende dal valore arbitrario del wallet_id.
    wallet_path = WALLET_REPORTS_ROOT / (split or "analysis") / "address_to_wallet.csv"
    if not wallet_path.exists():
        raise FileNotFoundError(f"manca il mapping wallet: {wallet_path}")
    wallet_mapping = pd.read_csv(wallet_path)
    wallet_mapping["address"] = wallet_mapping["address"].astype(str)
    wallet_mapping["wallet_id"] = pd.to_numeric(
        wallet_mapping["wallet_id"], errors="coerce"
    )
    if "confidence" not in wallet_mapping:
        # Alcuni report storici del clustering non riportano la confidenza:
        # l'assegnazione è comunque esplicita, quindi la trattiamo come 1.
        wallet_mapping["confidence"] = 1.0
    else:
        wallet_mapping["confidence"] = pd.to_numeric(
            wallet_mapping["confidence"], errors="coerce"
        ).fillna(0.0)
    wallet_mapping = wallet_mapping.dropna(subset=["wallet_id"])
    wallet_sizes = wallet_mapping.groupby("wallet_id").size().rename(
        "wallet_cluster_size"
    )
    wallet_features = wallet_mapping[["address", "wallet_id", "confidence"]].copy()
    wallet_features = wallet_features.merge(
        wallet_sizes, on="wallet_id", how="left"
    ).rename(columns={"confidence": "wallet_confidence"})
    wallet_features["wallet_is_singleton"] = (
        wallet_features["wallet_cluster_size"] == 1
    ).astype(float)

    # Calcoliamo anche le feature di attività a livello wallet a partire dai
    # flussi del campione. Queste feature non sono presenti nella tabella SQL
    # address-level e devono quindi essere costruite dopo il mapping.
    address_to_wallet = {
        row.address: f"wallet_{int(row.wallet_id)}"
        for row in wallet_mapping.itertuples(index=False)
    }

    def wallet_for(address: object) -> str | None:
        if pd.isna(address):
            return None
        address = str(address)
        return address_to_wallet.get(address, f"wallet_singleton_{address}")

    wallet_flows = flows.copy()
    wallet_flows["from_wallet"] = wallet_flows["from_address"].map(wallet_for)
    wallet_flows["to_wallet"] = wallet_flows["to_address"].map(wallet_for)
    wallet_flows = wallet_flows.dropna(
        subset=["transaction_id", "from_wallet", "to_wallet"]
    )

    internal_address_flows = wallet_flows[
        (wallet_flows["from_wallet"] == wallet_flows["to_wallet"])
        & wallet_flows["from_address"].notna()
        & wallet_flows["to_address"].notna()
    ].copy()
    internal_address_flows["from_address"] = internal_address_flows["from_address"].astype(str)
    internal_address_flows["to_address"] = internal_address_flows["to_address"].astype(str)
    internal_address_flows["flow_amount"] = pd.to_numeric(
        internal_address_flows["flow_amount"], errors="coerce"
    ).fillna(0.0)
    internal_out = internal_address_flows.groupby("from_address").agg(
        address_internal_out_degree=("to_address", "nunique"),
        address_internal_out_amount=("flow_amount", "sum"),
    )
    internal_in = internal_address_flows.groupby("to_address").agg(
        address_internal_in_degree=("from_address", "nunique"),
        address_internal_in_amount=("flow_amount", "sum"),
    )
    address_internal_features = internal_out.join(internal_in, how="outer").fillna(0.0)
    internal_activity = pd.concat(
        [
            internal_address_flows[["transaction_id", "from_address"]].rename(
                columns={"from_address": "address"}
            ),
            internal_address_flows[["transaction_id", "to_address"]].rename(
                columns={"to_address": "address"}
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()
    internal_activity_counts = internal_activity.groupby("address").size()
    address_internal_features["address_internal_activity_ratio"] = (
        internal_activity_counts.reindex(address_internal_features.index).fillna(0.0)
        / enriched.set_index("address")["activity_count"].reindex(
            address_internal_features.index
        ).fillna(0.0).clip(lower=1.0)
    )
    address_internal_features.index.name = "address"
    enriched_with_derived = enriched_with_derived.merge(
        address_internal_features.reset_index(), on="address", how="left"
    )

    wallet_participants = pd.concat(
        [
            wallet_flows[["transaction_id", "from_wallet"]].rename(
                columns={"from_wallet": "wallet_node"}
            ),
            wallet_flows[["transaction_id", "to_wallet"]].rename(
                columns={"to_wallet": "wallet_node"}
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()
    wallet_transaction_counts = wallet_participants.groupby("wallet_node").size()

    internal_flows = wallet_flows[
        wallet_flows["from_wallet"] == wallet_flows["to_wallet"]
    ].copy()
    internal_flows["flow_amount"] = pd.to_numeric(
        internal_flows["flow_amount"], errors="coerce"
    ).fillna(0.0)
    internal_features = internal_flows.groupby("from_wallet").agg(
        wallet_internal_transaction_count=("transaction_id", "nunique"),
        wallet_internal_amount=("flow_amount", "sum"),
    )

    wallet_activity = pd.DataFrame({
        "wallet_node": wallet_transaction_counts.index,
        "wallet_transaction_count": wallet_transaction_counts.to_numpy(),
    })
    wallet_activity = wallet_activity.merge(
        internal_features,
        left_on="wallet_node",
        right_index=True,
        how="left",
    )
    wallet_activity["wallet_internal_transaction_count"] = (
        wallet_activity["wallet_internal_transaction_count"].fillna(0.0)
    )
    wallet_activity["wallet_internal_amount"] = (
        wallet_activity["wallet_internal_amount"].fillna(0.0)
    )
    wallet_activity["wallet_internal_activity_ratio"] = (
        wallet_activity["wallet_internal_transaction_count"]
        / wallet_activity["wallet_transaction_count"].clip(lower=1)
    )
    wallet_features["wallet_node"] = wallet_features["wallet_id"].map(
        lambda value: f"wallet_{int(value)}"
    )
    wallet_features = wallet_features.merge(
        wallet_activity,
        on="wallet_node",
        how="left",
    ).drop(columns=["wallet_node"])

    # Il file unificato del PageRank contiene i tre algoritmi. Vengono prima
    # letti i punteggi wallet e poi, se presenti, quelli address. In questo
    # modo la pipeline può usare entrambe le granularità senza cambiare codice.
    def read_pagerank(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame(columns=[
                "node", "pagerank_basic", "pagerank_combined", "pagerank_paper"
            ])
        values = pd.read_csv(path)
        for column in ("pagerank_basic", "pagerank_combined", "pagerank_paper"):
            values[column] = pd.to_numeric(values.get(column, 0.0), errors="coerce").fillna(0.0)
        return values[["node", "pagerank_basic", "pagerank_combined", "pagerank_paper"]]

    wallet_pagerank = read_pagerank(
        PAGERANK_REPORTS_ROOT / (split or "analysis") / "pagerank_scores.csv"
    ).rename(columns={
        "pagerank_basic": "wallet_pagerank_basic",
        "pagerank_combined": "wallet_pagerank_combined",
        "pagerank_paper": "wallet_pagerank_paper",
    })
    if not wallet_pagerank.empty:
        wallet_pagerank["wallet_id"] = wallet_pagerank["node"].str.replace(
            "wallet_", "", regex=False
        )
        wallet_pagerank["wallet_id"] = pd.to_numeric(
            wallet_pagerank["wallet_id"], errors="coerce"
        )
        wallet_pagerank = wallet_pagerank.dropna(subset=["wallet_id"]).drop(
            columns=["node"]
        )
        wallet_features = wallet_features.merge(
            wallet_pagerank, on="wallet_id", how="left"
        )

    address_pagerank = read_pagerank(
        PAGERANK_REPORTS_ROOT / "address" / (split or "analysis") / "pagerank_scores.csv"
    ).rename(columns={
        "pagerank_basic": "address_pagerank_basic",
        "pagerank_combined": "address_pagerank_combined",
        "pagerank_paper": "address_pagerank_paper",
        "node": "address",
    })
    if not address_pagerank.empty:
        address_pagerank["address"] = address_pagerank["address"].astype(str)

    enriched = (
        enriched_with_derived
        .merge(wallet_features, on="address", how="left")
        .merge(address_pagerank, on="address", how="left")
    )

    return (
        enriched
        .infer_objects(copy=False)
        .fillna(
            {
                "coinjoin_score_sum": 0.0,
                "coinjoin_score_avg": 0.0,
                "coinjoin_candidate_count": 0.0,
                "geolocation_utc_offset": 0.0,
                "geolocation_activity_score": 0.0,
                "wallet_cluster_size": 0.0,
                "wallet_confidence": 0.0,
                "wallet_is_singleton": 0.0,
                "wallet_transaction_count": 0.0,
                "wallet_internal_transaction_count": 0.0,
                "wallet_internal_amount": 0.0,
                "wallet_internal_activity_ratio": 0.0,
                "wallet_pagerank_basic": 0.0,
                "wallet_pagerank_combined": 0.0,
                "wallet_pagerank_paper": 0.0,
                "address_pagerank_basic": 0.0,
                "address_pagerank_combined": 0.0,
                "address_pagerank_paper": 0.0,
                **address_internal_defaults,
                **metric_defaults,
            }
        )
    )



