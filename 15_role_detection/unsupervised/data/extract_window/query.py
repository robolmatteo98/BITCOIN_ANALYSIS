"""Query per l'estrazione dei flussi e dei metadati delle transazioni."""

WINDOW_QUERY = """
    WITH selected_transactions AS (
        SELECT id AS transaction_id
        FROM transaction
        WHERE id >= %s
        ORDER BY id
        LIMIT %s
    ),
    selected_flows AS (
        SELECT f.from_address, f.to_address, f.flow_amount, f.time,
               t.id AS transaction_id,
               EXISTS (
                   SELECT 1
                   FROM tx_input coinbase_input
                   WHERE coinbase_input.fk_transaction_id = t.id
                     AND coinbase_input.prev_transaction_id IS NULL
               ) AS is_coinbase
        FROM flows_view f
            JOIN transaction t ON t.id = f.txid
            JOIN selected_transactions s ON s.transaction_id = t.id
        WHERE f.to_address IS NOT NULL
    ),
    transaction_meta AS (
        SELECT
            transaction_id,
            COUNT(DISTINCT from_address) AS tx_sources,
            COUNT(DISTINCT to_address) AS tx_destinations,
            SUM(flow_amount) AS tx_total_amount,
            MIN(time) AS tx_time,
            BOOL_OR(is_coinbase) AS tx_is_coinbase
        FROM selected_flows
        WHERE from_address IS NOT NULL
          AND from_address <> to_address
        GROUP BY transaction_id
    ),
    classified_transactions AS (
        SELECT *,
            CASE
                WHEN tx_sources > 1 AND tx_destinations = 1 THEN 'many_to_one'
                WHEN tx_sources = 1 AND tx_destinations > 1 THEN 'one_to_many'
                WHEN tx_sources > 1 AND tx_destinations > 1 THEN 'many_to_many'
                ELSE 'one_to_one'
            END AS motif
        FROM transaction_meta
    )
    SELECT f.*, m.tx_sources, m.tx_destinations, m.tx_total_amount,
           m.tx_time, m.tx_is_coinbase, m.motif
    FROM selected_flows f
    LEFT JOIN classified_transactions m ON m.transaction_id = f.transaction_id
    ORDER BY f.transaction_id, f.from_address, f.to_address
"""
