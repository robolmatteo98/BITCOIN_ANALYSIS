"""Caricamento dei flussi e delle feature dal database."""

from __future__ import annotations

import pandas as pd

from .common import *  # noqa: F401,F403
from .common import _database_connection
from .derived_features import _attach_derived_features

def load_v1_dataset(
    limit: int = 1000,
    include_features: bool = True,
    include_wallet_features: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carica il dataset della v1 usando una finestra coerente.

    Quando ``transaction_ids`` è valorizzato, la selezione arriva dal manifest
    del wallet clustering e non viene ricostruita da una seconda query SQL.
    """
    if limit < 1:
        raise ValueError("limit deve essere positivo")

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

    with _database_connection() as connection:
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
    return flows, _attach_derived_features(flows, features, include_wallet_features=include_wallet_features)