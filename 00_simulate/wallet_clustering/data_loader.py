"""Caricamento dei dati Bitcoin necessari alla pipeline di clustering."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from db import database_parameters


WALLET_ROOT = Path(__file__).resolve().parent


def _select_transaction_windows(
    connection, limit: int, fit_limit: int, start_position: int = 0
):
    """Seleziona transazioni normali e coinbase nello stesso intervallo."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            WITH coinbase_transactions AS MATERIALIZED (
                SELECT DISTINCT fk_transaction_id AS transaction_id
                FROM tx_input
                WHERE prev_transaction_id IS NULL
            ), regular_transactions AS (
                SELECT t.id, t.fk_block_id,
                       ROW_NUMBER() OVER (ORDER BY t.id) AS regular_position
                FROM transaction t
                JOIN tx_output o ON o.fk_transaction_id = t.id
                JOIN address a ON a.id = o.fk_address_id
                LEFT JOIN coinbase_transactions c ON c.transaction_id = t.id
                WHERE c.transaction_id IS NULL
                GROUP BY t.id, t.fk_block_id
                ORDER BY t.id
            )
            SELECT id, fk_block_id, regular_position
            FROM regular_transactions
            WHERE regular_position > %s
              AND regular_position <= %s
            ORDER BY regular_position
            """,
            (start_position, start_position + limit),
        )
        regular_rows = cursor.fetchall()

        if not regular_rows:
            return [], [], []

        fit_end_position = start_position + fit_limit
        fit_regular = [
            row for row in regular_rows if row[2] <= fit_end_position
        ]
        evaluation_regular = [
            row for row in regular_rows if row[2] > fit_end_position
        ]
        fit_max_block = max(row[1] for row in fit_regular)
        evaluation_max_block = max(row[1] for row in regular_rows)
        fit_min_block = min(row[1] for row in regular_rows)

        cursor.execute(
            """
            SELECT DISTINCT t.id, t.fk_block_id
            FROM transaction t
            JOIN tx_input i ON i.fk_transaction_id = t.id
            JOIN tx_output o ON o.fk_transaction_id = t.id
            JOIN address a ON a.id = o.fk_address_id
            WHERE i.prev_transaction_id IS NULL
              AND t.fk_block_id BETWEEN %s AND %s
            ORDER BY t.id
            """,
            (fit_min_block, evaluation_max_block),
        )
        coinbase_rows = cursor.fetchall()

    fit_ids = [row[0] for row in fit_regular]
    fit_ids.extend(
        transaction_id
        for transaction_id, block_id in coinbase_rows
        if block_id <= fit_max_block
    )
    evaluation_ids = [row[0] for row in evaluation_regular]
    evaluation_ids.extend(
        transaction_id
        for transaction_id, block_id in coinbase_rows
        if block_id > fit_max_block
    )
    fit_ids = sorted(set(fit_ids))
    evaluation_ids = sorted(set(evaluation_ids))
    transaction_ids = sorted(set(fit_ids + evaluation_ids))
    return transaction_ids, fit_ids, evaluation_ids


def load_module(name: str, path: Path):
    """Carica un detector dal suo file senza ambiguita tra gli algorithm.py."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"impossibile caricare {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_transactions(
    database: str | None,
    limit: int | None,
    fit_limit: int | None = None,
    start_position: int = 0,
):
    """Legge transazioni, input, output, script type e score CoinJoin.

    ``limit`` indica il numero di transazioni non-coinbase richieste. Le
    coinbase appartenenti allo stesso intervallo di blocchi vengono aggiunte
    al manifest per mantenere disponibili le feature sulle ricompense.

    Gli input ricevono lo script type dell'output precedente che stanno
    spendendo. Questo e il tipo corretto da confrontare con gli output nuovi.
    """
    import psycopg2

    if fit_limit is None:
        fit_limit = limit
    with psycopg2.connect(**database_parameters(database)) as connection:
        with connection.cursor() as cursor:
            # Il prefisso ordinato verra usato come storico; il resto sara la
            # finestra futura di analisi.
            if limit is None:
                raise ValueError("limit è richiesto per il campionamento riproducibile")
            transaction_ids, fit_ids, evaluation_ids = _select_transaction_windows(
                connection, limit, fit_limit, start_position
            )
            if not transaction_ids:
                return (
                    pd.DataFrame(columns=["tx_id", "address", "amount", "timestamp", "script_type"]),
                    pd.DataFrame(columns=["tx_id", "output_index", "address", "amount", "script_type"]),
                    pd.DataFrame(columns=["transaction_id", "coinjoin_score", "candidate"]),
                    transaction_ids, fit_ids, evaluation_ids,
                )

            # Un input non contiene il proprio script di pagamento: lo
            # recuperiamo dall'output precedente tramite prev_transaction_id e
            # prev_vout.
            cursor.execute(
                """
                SELECT i.fk_transaction_id AS tx_id, a.code AS address,
                       previous_output.amount, b.time AS timestamp,
                       COALESCE(st.code, 'UNKNOWN') AS script_type
                FROM tx_input i
                JOIN tx_output previous_output
                  ON previous_output.fk_transaction_id = i.prev_transaction_id
                 AND previous_output.n = i.prev_vout
                JOIN address a ON a.id = previous_output.fk_address_id
                LEFT JOIN script_type st ON st.id = previous_output.fk_script_type_id
                JOIN transaction t ON t.id = i.fk_transaction_id
                JOIN block b ON b.id = t.fk_block_id
                WHERE i.fk_transaction_id = ANY(%s) AND a.code IS NOT NULL
                ORDER BY i.fk_transaction_id, i.id
                """,
                (transaction_ids,),
            )
            inputs = pd.DataFrame(
                cursor.fetchall(),
                columns=["tx_id", "address", "amount", "timestamp", "script_type"],
            )

            # Gli output correnti sono i candidati change e portano il tipo di
            # script assegnato dal decoder dei file .dat.
            cursor.execute(
                """
                SELECT o.fk_transaction_id AS tx_id, o.n AS output_index,
                       a.code AS address, o.amount,
                       COALESCE(st.code, 'UNKNOWN') AS script_type
                FROM tx_output o
                LEFT JOIN address a ON a.id = o.fk_address_id
                LEFT JOIN script_type st ON st.id = o.fk_script_type_id
                WHERE o.fk_transaction_id = ANY(%s)
                ORDER BY o.fk_transaction_id, o.n
                """,
                (transaction_ids,),
            )
            outputs = pd.DataFrame(
                cursor.fetchall(),
                columns=["tx_id", "output_index", "address", "amount", "script_type"],
            ).dropna(subset=["address"])

            # CoinJoin viene calcolato sulla stessa finestra temporale, prima
            # del clustering, per poter bloccare le fusioni sospette.
            cursor.execute(
                """
                SELECT t.id, t.n_inputs,
                       COALESCE(ARRAY_AGG(o.amount ORDER BY o.n)
                                FILTER (WHERE o.id IS NOT NULL),
                                ARRAY[]::numeric[])
                FROM transaction t
                LEFT JOIN tx_output o ON o.fk_transaction_id = t.id
                WHERE t.id = ANY(%s)
                GROUP BY t.id, t.n_inputs
                ORDER BY t.id
                """,
                (transaction_ids,),
            )
            coinjoin_module = load_module(
                "coinjoin_detector", WALLET_ROOT / "coinjoin_detection" / "algorithm.py"
            )
            coinjoin_rows = []
            for transaction_id, n_inputs, output_amounts in cursor.fetchall():
                result = coinjoin_module.classify_transaction(n_inputs, output_amounts or [])
                coinjoin_rows.append({
                    "transaction_id": transaction_id,
                    "coinjoin_score": result["score"],
                    "candidate": result["score"] >= 0.75,
                })

    return inputs, outputs, pd.DataFrame(coinjoin_rows), transaction_ids, fit_ids, evaluation_ids
