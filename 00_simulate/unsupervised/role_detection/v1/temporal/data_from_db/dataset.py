"""Caricamento dei flussi e delle feature dal database."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from .common import *  # noqa: F401,F403
from .common import _database_connection
from .derived_features import _attach_derived_features
from role_detection.utils.historical_context import (
    attach_historical_context,
    build_historical_context,
)

def load_wallet_manifest() -> dict[str, object]:
    """Carica e valida la finestra prodotta dal wallet clustering."""
    if not WALLET_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            "manca il manifest del wallet clustering: "
            f"{WALLET_MANIFEST_PATH}. Eseguire prima wallet_clustering/main.py."
        )
    manifest = json.loads(WALLET_MANIFEST_PATH.read_text(encoding="utf-8"))
    transaction_ids = manifest.get("transaction_ids")
    fit_ids = manifest.get("fit_transaction_ids", manifest.get("history_transaction_ids"))
    evaluation_ids = manifest.get(
        "evaluation_transaction_ids", manifest.get("analysis_transaction_ids")
    )
    if not isinstance(transaction_ids, list) or not isinstance(fit_ids, list) or not isinstance(evaluation_ids, list):
        raise ValueError("manifest wallet non valido: mancano gli elenchi di transaction_id")
    if len(transaction_ids) != len(fit_ids) + len(evaluation_ids):
        raise ValueError("manifest wallet non valido: fit ed evaluation non ricostruiscono la finestra")
    return manifest


def load_v1_dataset(
    database: str | None = None,
    limit: int = 1000,
    fit_limit: int = 0,
    include_features: bool = True,
    include_wallet_features: bool = True,
    transaction_ids: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carica il dataset della v1 usando una finestra coerente.

    Quando ``transaction_ids`` è valorizzato, la selezione arriva dal manifest
    del wallet clustering e non viene ricostruita da una seconda query SQL.
    """
    if limit < 1 or fit_limit < 0 or fit_limit > limit:
        raise ValueError(
            "limit deve essere positivo e fit_limit deve stare tra 0 e limit"
        )

    if transaction_ids is not None:
        transaction_ids = [int(value) for value in transaction_ids]
        if len(transaction_ids) != limit:
            raise ValueError(
                "il manifest contiene un numero di transazioni diverso da --limit"
            )

    if transaction_ids is None:
        selected_transactions_sql = """
            SELECT DISTINCT t.id AS transaction_id
            FROM transaction t
            JOIN tx_output output
              ON output.fk_transaction_id = t.id
            JOIN address output_address
              ON output_address.id = output.fk_address_id
            WHERE t.n_inputs = 0
               OR EXISTS (
                    SELECT 1
                    FROM tx_input input_row
                    JOIN tx_output previous_output
                      ON previous_output.fk_transaction_id = input_row.prev_transaction_id
                     AND previous_output.n = input_row.prev_vout
                    JOIN address input_address
                      ON input_address.id = previous_output.fk_address_id
                    WHERE input_row.fk_transaction_id = t.id
               )
            ORDER BY t.id
            LIMIT %s
        """
        selected_transactions_params = (limit,)
    else:
        # Il manifest è la sorgente di verità: gli ID sono già stati scelti
    # dalla pipeline wallet sulla stessa fit/evaluation window.
        selected_transactions_sql = "SELECT unnest(%s::bigint[]) AS transaction_id"
        selected_transactions_params = (transaction_ids,)

    # Seleziono contesto + finestra in ordine di transaction.id. La selezione
    # include anche le coinbase, purché abbiano almeno un output decodificato.
    # Nessun dato successivo al cutoff entra nel DB.
    flows_query = f"""
        WITH selected_transactions AS ({selected_transactions_sql})
        SELECT f.from_address, f.to_address, f.flow_amount, f.time,
               t.id AS transaction_id,
               (t.n_inputs = 0) AS is_coinbase
        FROM flows_view f
        JOIN transaction t
          ON t.id = f.txid
        JOIN selected_transactions s
          ON t.id = s.transaction_id
        WHERE f.to_address IS NOT NULL
        ORDER BY t.id, f.from_address, f.to_address
    """

    with _database_connection(database) as connection:
        with connection.cursor() as cursor:
            cursor.execute(flows_query, selected_transactions_params)
            flow_values = cursor.fetchall()
            flow_columns = [description[0] for description in cursor.description]

        flows = pd.DataFrame(flow_values, columns=flow_columns)
        if flows.empty:
            return flows, pd.DataFrame()
        if not include_features:
            return flows, pd.DataFrame()

        # Le feature vengono calcolate dalla funzione SQL sullo stesso insieme di txid, evitando di leggere la address_feature_summary globale.
        tx_ids = flows["transaction_id"].dropna().astype(int).unique().tolist()
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM address_feature_summary_for_transactions(%s::bigint[])
                """,
                (tx_ids,),
            )
            feature_values = cursor.fetchall()
            feature_columns = [description[0] for description in cursor.description]

    # flows = una riga per ogni flusso address → address
    # features = una riga per ogni address
    features = pd.DataFrame(feature_values, columns=feature_columns)
    return flows, _attach_derived_features(
        flows, features, include_wallet_features=include_wallet_features
    )


def load_scoped_features(
    database: str | None,
    transaction_ids: list[int],
    flows: pd.DataFrame | None = None,
    split: str | None = None,
    include_wallet_features: bool = True,
) -> pd.DataFrame:
    """Carica le feature SQL limitandole a un insieme di transazioni."""
    if not transaction_ids:
        return pd.DataFrame()

    with _database_connection(database) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM address_feature_summary_for_transactions(%s::bigint[])
                """,
                (transaction_ids,),
            )
            feature_values = cursor.fetchall()
            feature_columns = [description[0] for description in cursor.description]

    features = pd.DataFrame(feature_values, columns=feature_columns)
    if flows is None:
        raise ValueError("flows è richiesto per aggregare le feature CoinJoin per address")
    enriched = _attach_derived_features(
        flows,
        features,
        split=split,
        include_wallet_features=include_wallet_features,
    )
    addresses = pd.unique(
        pd.concat([flows["from_address"], flows["to_address"]], ignore_index=True).dropna()
    ).astype(str).tolist()
    context = load_historical_context(
        database,
        addresses,
        cutoff_transaction_id=min(int(value) for value in transaction_ids),
        split=split,
    )
    return attach_historical_context(enriched, context)


def load_historical_context(
    database: str | None,
    target_addresses: list[str],
    cutoff_transaction_id: int,
    split: str | None = None,
) -> pd.DataFrame:
    """Carica e salva il contesto precedente al primo tx della finestra."""

    if not target_addresses:
        return pd.DataFrame(columns=["address"])

    with _database_connection(database) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT f.from_address, f.to_address, f.flow_amount, f.time,
                       f.txid AS transaction_id,
                       EXISTS (
                           SELECT 1
                           FROM tx_input coinbase_input
                           WHERE coinbase_input.fk_transaction_id = t.id
                             AND coinbase_input.prev_transaction_id IS NULL
                       ) AS is_coinbase
                FROM flows_view f
                JOIN transaction t ON t.id = f.txid
                WHERE t.id < %s
                  AND (f.from_address = ANY(%s) OR f.to_address = ANY(%s))
                ORDER BY t.id
                """,
                (cutoff_transaction_id, target_addresses, target_addresses),
            )
            values = cursor.fetchall()
            columns = [description[0] for description in cursor.description]

    historical_flows = pd.DataFrame(values, columns=columns)
    context = build_historical_context(
        historical_flows,
        target_addresses=target_addresses,
    )

    if split:
        output_dir = GRAPH_METRICS_REPORTS_ROOT.parent / "historical_context" / split
        output_dir.mkdir(parents=True, exist_ok=True)
        context.to_csv(output_dir / "address_historical_context.csv", index=False)
    return context


