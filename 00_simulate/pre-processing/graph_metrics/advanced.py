"""Metriche temporali, UTXO e motif per il preprocessing Bitcoin.

Le funzioni qui presenti producono segnali descrittivi separati dalle feature
della GAE. In questo modo possiamo controllare prima la qualità dei risultati
e decidere quali segnali usare nel modello.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAGERANK_SRC = ROOT / "00_simulate" / "pre-processing" / "pagerank" / "bitcoin_pagerank" / "src"
if str(PAGERANK_SRC) not in sys.path:
    sys.path.insert(0, str(PAGERANK_SRC))

from utils.load_db import database_parameters, load_wallet_mapping

SATOSHIS_PER_BTC = 100_000_000.0


def calculate_motifs(edges: list[dict[str, object]]) -> list[dict[str, object]]:
    """Conta i pattern direzionali osservati nelle transazioni.

    Una transazione con più sorgenti e una sola destinazione è `many_to_one`,
    mentre una con una sola sorgente e più destinazioni è `one_to_many`.
    I conteggi vengono poi attribuiti ai nodi coinvolti come sorgenti o
    destinazioni. Esempio: due input e un output incrementano il conteggio
    `many_to_one` dei due nodi sorgente e quello ricevuto dal nodo destinazione.
    """
    transactions: dict[object, dict[str, set[str]]] = defaultdict(
        lambda: {"src": set(), "dst": set()}
    )
    for edge in edges:
        tx_id = edge.get("tx_id")
        if tx_id is None:
            continue
        transactions[tx_id]["src"].add(str(edge["src"]))
        transactions[tx_id]["dst"].add(str(edge["dst"]))

    metrics: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "motif_many_to_one_sent": 0,
            "motif_one_to_many_sent": 0,
            "motif_many_to_many_sent": 0,
            "motif_many_to_one_received": 0,
            "motif_one_to_many_received": 0,
            "motif_many_to_many_received": 0,
            "motif_transactions_as_source": 0,
            "motif_transactions_as_destination": 0,
        }
    )
    for groups in transactions.values():
        source_count = len(groups["src"])
        destination_count = len(groups["dst"])
        if source_count > 1 and destination_count == 1:
            motif = "many_to_one"
        elif source_count == 1 and destination_count > 1:
            motif = "one_to_many"
        elif source_count > 1 and destination_count > 1:
            motif = "many_to_many"
        else:
            continue
        for node in groups["src"]:
            metrics[node][f"motif_{motif}_sent"] += 1
            metrics[node]["motif_transactions_as_source"] += 1
        for node in groups["dst"]:
            metrics[node][f"motif_{motif}_received"] += 1
            metrics[node]["motif_transactions_as_destination"] += 1

    return [
        {"node": node, **values}
        for node, values in sorted(metrics.items())
    ]


def load_utxo_lifetimes(
    database: str | None,
    transaction_limit: int,
    transaction_offset: int,
    wallet_mapping: str | Path | None = None,
) -> list[dict[str, object]]:
    """Calcola la vita degli UTXO spesi nella finestra selezionata.

    Per ogni input si guarda il timestamp dell'output precedente e quello della
    transazione che lo spende. L'età è la differenza tra i due timestamp.
    Questa è una misura osservabile: gli UTXO ancora non spesi non hanno una
    data finale e non vengono trattati come se fossero stati spesi.
    """
    import psycopg2

    address_to_wallet = (
        load_wallet_mapping(wallet_mapping) if wallet_mapping is not None else None
    )
    query = """
        WITH selected_transactions AS (
            SELECT id
            FROM transaction
            ORDER BY id
            LIMIT %s OFFSET %s
        )
        SELECT src.code,
               previous_output.amount,
               previous_block.time AS created_time,
               current_block.time AS spent_time
        FROM tx_input input_row
        JOIN selected_transactions selected
          ON selected.id = input_row.fk_transaction_id
        JOIN transaction current_transaction
          ON current_transaction.id = input_row.fk_transaction_id
        JOIN block current_block
          ON current_block.id = current_transaction.fk_block_id
        JOIN tx_output previous_output
          ON previous_output.fk_transaction_id = input_row.prev_transaction_id
         AND previous_output.n = input_row.prev_vout
        JOIN transaction previous_transaction
          ON previous_transaction.id = previous_output.fk_transaction_id
        JOIN block previous_block
          ON previous_block.id = previous_transaction.fk_block_id
        JOIN address src
          ON src.id = previous_output.fk_address_id
    """
    values_by_node: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with psycopg2.connect(**database_parameters(database)) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, (transaction_limit, transaction_offset))
            for address, amount, created_time, spent_time in cursor.fetchall():
                if created_time is None or spent_time is None:
                    continue
                node = str(address)
                if address_to_wallet is not None:
                    node = address_to_wallet.get(node)
                    if node is None:
                        continue
                age_days = max(
                    0.0, (float(spent_time) - float(created_time)) / 86_400.0
                )
                amount_btc = float(amount or 0.0)
                values_by_node[node].append((age_days, amount_btc))

    rows: list[dict[str, object]] = []
    for node, values in sorted(values_by_node.items()):
        ages = [age for age, _ in values]
        coin_days = sum(age * amount for age, amount in values)
        rows.append({
            "node": node,
            "utxo_spent_count": len(values),
            "utxo_mean_lifetime_days": statistics.fmean(ages),
            "utxo_median_lifetime_days": statistics.median(ages),
            "utxo_max_lifetime_days": max(ages),
            "utxo_coin_days_destroyed": coin_days,
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Scrive un CSV anche quando il risultato è vuoto."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0])
    else:
        fieldnames = ["node"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
