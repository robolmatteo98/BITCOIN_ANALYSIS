#!/usr/bin/env python3
"""Scansiona finestre temporali e misura la loro varietà strutturale."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SIMULATE_ROOT = PROJECT_ROOT / "00_simulate"
if str(SIMULATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATE_ROOT))

from wallet_clustering.db import database_parameters  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "07_reports" / "pre-processing" / "window_scan"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=None)
    parser.add_argument("--window-size", type=int, default=20000)
    parser.add_argument("--fit-size", type=int, default=16000)
    parser.add_argument("--start-position", type=int, default=0)
    parser.add_argument("--end-position", type=int, default=120000)
    parser.add_argument("--step", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "window_statistics.csv")
    args = parser.parse_args()
    if args.window_size < 1 or args.fit_size < 1 or args.fit_size >= args.window_size:
        parser.error("servono window-size e fit-size positivi, con fit-size < window-size")
    if args.start_position < 0 or args.end_position <= args.start_position:
        parser.error("intervallo di posizioni non valido")
    if args.step < 1:
        parser.error("step deve essere positivo")
    return args


def scan_windows(args: argparse.Namespace) -> list[dict[str, object]]:
    import psycopg2

    query = """
        WITH coinbase_transactions AS MATERIALIZED (
            SELECT DISTINCT fk_transaction_id AS transaction_id
            FROM tx_input
            WHERE prev_transaction_id IS NULL
        ), regular_transactions AS MATERIALIZED (
            SELECT t.id, t.fk_block_id,
                   ROW_NUMBER() OVER (ORDER BY t.id) AS position
            FROM transaction t
            JOIN tx_output o ON o.fk_transaction_id = t.id
            JOIN address a ON a.id = o.fk_address_id
            LEFT JOIN coinbase_transactions c ON c.transaction_id = t.id
            WHERE c.transaction_id IS NULL
            GROUP BY t.id, t.fk_block_id
        ), candidate_starts AS (
            SELECT generate_series(%s, %s, %s)::bigint AS start_position
        ), selected AS MATERIALIZED (
            SELECT c.start_position,
                   r.id AS transaction_id,
                   r.fk_block_id,
                   CASE
                       WHEN r.position <= c.start_position + %s
                       THEN 'fit' ELSE 'evaluation'
                   END AS split
            FROM candidate_starts c
            JOIN regular_transactions r
              ON r.position > c.start_position
             AND r.position <= c.start_position + %s
        ), bounds AS (
            SELECT start_position,
                   MIN(fk_block_id) AS first_block,
                   MAX(fk_block_id) AS last_block,
                   COUNT(*) AS regular_transaction_count
            FROM selected
            GROUP BY start_position
            HAVING COUNT(*) = %s
        ), flow_base AS MATERIALIZED (
            SELECT s.start_position, s.split,
                   f.txid AS transaction_id,
                   f.from_address, f.to_address
            FROM selected s
            JOIN bounds b USING (start_position)
            JOIN flows_view f ON f.txid = s.transaction_id
        ), flow_summary AS (
            SELECT start_position, split,
                   COUNT(*) AS flow_rows,
                   COUNT(DISTINCT transaction_id) AS transactions_with_flows,
                   COUNT(DISTINCT from_address)
                       FILTER (WHERE from_address IS NOT NULL) AS source_nodes,
                   COUNT(DISTINCT to_address)
                       FILTER (WHERE to_address IS NOT NULL) AS target_nodes,
                   COUNT(DISTINCT (from_address, to_address))
                       FILTER (WHERE from_address IS NOT NULL AND to_address IS NOT NULL)
                       AS unique_directed_edges
            FROM flow_base
            GROUP BY start_position, split
        ), endpoint_counts AS (
            SELECT start_position, split, address, COUNT(*) AS occurrences
            FROM (
                SELECT start_position, split, from_address AS address
                FROM flow_base WHERE from_address IS NOT NULL
                UNION ALL
                SELECT start_position, split, to_address AS address
                FROM flow_base WHERE to_address IS NOT NULL
            ) endpoints
            GROUP BY start_position, split, address
        ), endpoint_summary AS (
            SELECT start_position, split,
                   COUNT(*) AS unique_nodes,
                   MAX(occurrences)::double precision
                       / NULLIF(SUM(occurrences), 0) AS max_address_flow_share
            FROM endpoint_counts
            GROUP BY start_position, split
        ), coinbase_summary AS (
            SELECT b.start_position,
                   COUNT(DISTINCT c.transaction_id) AS coinbase_transactions,
                   COUNT(DISTINCT c.transaction_id)
                       FILTER (WHERE t.fk_block_id <= b.first_block) AS unused_boundary_count
            FROM bounds b
            LEFT JOIN transaction t
              ON t.fk_block_id BETWEEN b.first_block AND b.last_block
            LEFT JOIN coinbase_transactions c ON c.transaction_id = t.id
            GROUP BY b.start_position
        )
        SELECT b.start_position, b.first_block, b.last_block,
               b.regular_transaction_count,
               f.split,
               COALESCE(f.flow_rows, 0),
               COALESCE(f.transactions_with_flows, 0),
               COALESCE(f.source_nodes, 0),
               COALESCE(f.target_nodes, 0),
               COALESCE(f.unique_directed_edges, 0),
               COALESCE(e.unique_nodes, 0),
               COALESCE(e.max_address_flow_share, 0),
               COALESCE(c.coinbase_transactions, 0)
        FROM bounds b
        CROSS JOIN (VALUES ('fit'::text), ('evaluation'::text)) splits(split)
        LEFT JOIN flow_summary f
          ON f.start_position = b.start_position AND f.split = splits.split
        LEFT JOIN endpoint_summary e
          ON e.start_position = b.start_position AND e.split = splits.split
        LEFT JOIN coinbase_summary c
          ON c.start_position = b.start_position
        ORDER BY b.start_position, splits.split
    """
    params = (
        args.start_position,
        args.end_position,
        args.step,
        args.fit_size,
        args.window_size,
        args.window_size,
    )
    with psycopg2.connect(**database_parameters(args.database)) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            rows = cursor.fetchall()

    columns = [
        "start_position", "first_block", "last_block", "regular_transaction_count",
        "split", "flow_rows", "transactions_with_flows", "source_nodes",
        "target_nodes", "unique_directed_edges", "unique_nodes",
        "max_address_flow_share", "coinbase_transactions",
    ]
    return [dict(zip(columns, row)) for row in rows]


def main() -> int:
    args = parse_args()
    rows = scan_windows(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    print(f"Finestre analizzate: {len({row['start_position'] for row in rows})}")
    print(f"Statistiche salvate in: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
