"""Preparazione dei dati per la role detection temporale base."""

from __future__ import annotations

import pandas as pd

from .data_from_db_temporal import (
    aggregate_wallet_transactions,
    complete_wallet_mapping,
    load_combined_wallet_mapping,
)
from role_detection.v0.shared.graph_builder import build_graph_data


def split_transactions(rows: pd.DataFrame, history_limit: int):
    """Divide le righe per transaction id mantenendo l'ordine del database."""

    transaction_ids = list(rows["transaction_id"].dropna().drop_duplicates())
    history_ids = transaction_ids[:history_limit]
    analysis_ids = transaction_ids[history_limit:]
    history = rows[rows["transaction_id"].isin(history_ids)].copy()
    analysis = rows[rows["transaction_id"].isin(analysis_ids)].copy()
    return history, analysis, history_ids, analysis_ids


def build_data(rows: pd.DataFrame, seed: int):
    """Costruisce il grafo base a partire dai flussi del periodo indicato."""

    # [(from, to, flow, time)_1, ..., (...)_N]
    transactions = [
        (row.from_address, row.to_address, row.flow_amount, row.time)
        for row in rows.itertuples(index=False)
    ]
    return build_graph_data(transactions, seed=seed)


def prepare_periods(rows: pd.DataFrame, entity: str, history_limit: int, seed: int):
    """Divide i periodi, aggrega eventualmente i wallet e costruisce i grafi."""

    # Divide le transazioni in due DataFrame, history e analysis, ritornando anche i rispettivi indici (liste)
    history_rows, analysis_rows, history_ids, analysis_ids = split_transactions(
        rows, history_limit
    )
    if history_rows.empty or analysis_rows.empty:
        raise ValueError("servono sia transazioni storiche sia transazioni nella finestra")

    # modalità WALLET
    if entity == "wallet":
        # Gli endpoint non ancora associati vengono mantenuti come singleton.
        wallet_mapping = complete_wallet_mapping(
            pd.concat([history_rows, analysis_rows], ignore_index=True),
            load_combined_wallet_mapping(),
        )
        history_rows = aggregate_wallet_transactions(history_rows, wallet_mapping)
        analysis_rows = aggregate_wallet_transactions(analysis_rows, wallet_mapping)
        if history_rows.empty or analysis_rows.empty:
            raise ValueError("i mapping wallet non producono flussi sufficienti")

    return (
        build_data(history_rows, seed),
        build_data(analysis_rows, seed),
        history_ids,
        analysis_ids,
    )
