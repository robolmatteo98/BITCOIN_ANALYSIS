"""Aggregazione causale dello storico per le pipeline di role detection.

Il contesto storico non sostituisce la history della modalità temporal: è uno
snapshot compatto delle transazioni precedenti alla finestra analizzata.
L'output è volutamente indipendente da v1, v2 e v3, così può essere riusato
da tutte le rappresentazioni senza duplicare la logica di aggregazione.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


HISTORICAL_CONTEXT_FEATURES = (
    "context_incoming_degree",
    "context_outgoing_degree",
    "context_incoming_counterparties",
    "context_outgoing_counterparties",
    "context_received_output_count",
    "context_spent_output_count",
    "context_coinbase_received_count",
    "context_coinbase_received_amount",
    "context_total_received",
    "context_total_sent",
    "context_net_flow",
    "context_estimated_balance",
    "context_first_seen_days",
    "context_last_seen_days",
    "context_active_span_days",
    "context_active_days",
    "context_transaction_count",
    "context_has_history",
)

_REQUIRED_COLUMNS = {"from_address", "to_address", "flow_amount", "time"}


def build_historical_context(
    historical_flows: pd.DataFrame,
    target_addresses: Iterable[str] | None = None,
    *,
    reference_time: float | None = None,
) -> pd.DataFrame:
    """Costruisce le statistiche storiche per gli address della finestra corrente.

    Parameters
    ----------
    historical_flows:
        Flussi osservati prima della finestra di analisi. Il DataFrame può
        contenere anche gli address non presenti nella finestra corrente.
    target_addresses:
        Address da restituire, normalmente quelli presenti nella finestra
        corrente. Se omesso, vengono restituiti tutti gli address storici.
    reference_time:
        Timestamp usato per calcolare l'età di prima/ultima osservazione. Se
        omesso, viene usato l'ultimo timestamp dello storico disponibile.

    Returns
    -------
    pandas.DataFrame
        Una riga per address e solo colonne numeriche più ``address``. Gli
        address senza storico restano presenti con valori zero; questo rende
        esplicita la differenza tra un nodo già noto e un nodo cold-start.

    Notes
    -----
    Le feature sono calcolate esclusivamente su ``historical_flows``. Non c'è
    accesso al database e non viene usata alcuna informazione della finestra
    futura, quindi il componente è adatto a una pipeline causale.
    """

    _validate_columns(historical_flows)
    frame = _normalise_flows(historical_flows)

    requested = _normalise_addresses(target_addresses)
    if requested is None:
        requested = sorted(
            set(frame["from_address"].dropna())
            | set(frame["to_address"].dropna())
        )

    result = pd.DataFrame({"address": requested}).set_index("address")

    if not requested or frame.empty:
        return result.reset_index().reindex(columns=["address", *HISTORICAL_CONTEXT_FEATURES], fill_value=0.0)

    target_set = set(requested)
    frame = frame[
        frame["from_address"].isin(target_set)
        | frame["to_address"].isin(target_set)
    ].copy()
    if frame.empty:
        return result.reset_index().reindex(columns=["address", *HISTORICAL_CONTEXT_FEATURES], fill_value=0.0)

    if reference_time is None:
        reference_time = float(frame["time"].max())
    else:
        reference_time = float(reference_time)

    incoming = frame[frame["to_address"].isin(target_set)].copy()
    outgoing = frame[frame["from_address"].isin(target_set)].copy()

    incoming_stats = incoming.groupby("to_address", sort=False).agg(
        context_incoming_degree=("transaction_id", "nunique"),
        context_incoming_counterparties=("from_address", "nunique"),
        context_received_output_count=("flow_amount", "size"),
        context_total_received=("flow_amount", "sum"),
    )
    outgoing_stats = outgoing.groupby("from_address", sort=False).agg(
        context_outgoing_degree=("transaction_id", "nunique"),
        context_outgoing_counterparties=("to_address", "nunique"),
        context_spent_output_count=("flow_amount", "size"),
        context_total_sent=("flow_amount", "sum"),
    )

    events = pd.concat(
        [
            frame[["from_address", "time", "transaction_id"]].rename(
                columns={"from_address": "address"}
            ),
            frame[["to_address", "time", "transaction_id"]].rename(
                columns={"to_address": "address"}
            ),
        ],
        ignore_index=True,
    )
    event_stats = events.groupby("address", sort=False).agg(
        context_first_seen_time=("time", "min"),
        context_last_seen_time=("time", "max"),
        context_transaction_count=("transaction_id", "nunique"),
        context_active_days=("time", lambda values: values.astype("int64").floordiv(86400).nunique()),
    )

    for stats in (incoming_stats, outgoing_stats, event_stats):
        result = result.join(stats, how="left")

    if "is_coinbase" in incoming:
        coinbase = incoming[incoming["is_coinbase"]]
        coinbase_stats = coinbase.groupby("to_address", sort=False).agg(
            context_coinbase_received_count=("transaction_id", "nunique"),
            context_coinbase_received_amount=("flow_amount", "sum"),
        )
        result = result.join(coinbase_stats, how="left")

    result = result.fillna(0.0)
    has_history = result["context_transaction_count"] > 0
    result["context_net_flow"] = (
        result["context_total_received"] - result["context_total_sent"]
    )
    result["context_estimated_balance"] = result["context_net_flow"]
    result["context_first_seen_days"] = (
        reference_time - result.pop("context_first_seen_time")
    ) / 86400.0
    result["context_last_seen_days"] = (
        reference_time - result.pop("context_last_seen_time")
    ) / 86400.0
    result.loc[~has_history, ["context_first_seen_days", "context_last_seen_days"]] = 0.0
    result["context_active_span_days"] = (
        result["context_first_seen_days"] - result["context_last_seen_days"]
    ).clip(lower=0.0)
    result["context_has_history"] = has_history.astype(float)

    return result.reset_index()[["address", *HISTORICAL_CONTEXT_FEATURES]]


def attach_historical_context(
    address_features: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    """Unisce lo snapshot storico alle feature scoped degli address."""

    if "address" not in address_features:
        raise ValueError("le feature degli address devono contenere la colonna 'address'")
    if context.empty:
        enriched = address_features.copy()
        for feature in HISTORICAL_CONTEXT_FEATURES:
            enriched[feature] = 0.0
        return enriched

    enriched = address_features.copy()
    enriched["address"] = enriched["address"].astype(str)
    snapshot = context.copy()
    snapshot["address"] = snapshot["address"].astype(str)
    snapshot = snapshot[["address", *HISTORICAL_CONTEXT_FEATURES]]
    enriched = enriched.merge(snapshot, on="address", how="left")
    enriched[list(HISTORICAL_CONTEXT_FEATURES)] = enriched[
        list(HISTORICAL_CONTEXT_FEATURES)
    ].fillna(0.0)
    return enriched


def _validate_columns(flows: pd.DataFrame) -> None:
    missing = _REQUIRED_COLUMNS - set(flows.columns)
    if missing:
        raise ValueError(
            "colonne mancanti per il contesto storico: "
            + ", ".join(sorted(missing))
        )


def _normalise_flows(flows: pd.DataFrame) -> pd.DataFrame:
    """Normalizza le colonne senza modificare il DataFrame passato dal chiamante."""

    frame = flows.copy()
    frame = frame.dropna(subset=["from_address", "to_address", "time"])
    frame["from_address"] = frame["from_address"].astype(str)
    frame["to_address"] = frame["to_address"].astype(str)
    frame["flow_amount"] = pd.to_numeric(frame["flow_amount"], errors="coerce").fillna(0.0)
    frame["time"] = pd.to_numeric(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"])
    if "transaction_id" not in frame:
        frame["transaction_id"] = frame.index.astype(str)
    frame["transaction_id"] = frame["transaction_id"].astype(str)
    if "is_coinbase" in frame:
        frame["is_coinbase"] = frame["is_coinbase"].fillna(False).astype(bool)
    return frame


def _normalise_addresses(addresses: Iterable[str] | None) -> list[str] | None:
    if addresses is None:
        return None
    return sorted({str(address) for address in addresses if pd.notna(address)})

