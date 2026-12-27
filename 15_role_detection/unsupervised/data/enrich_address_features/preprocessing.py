"""Preprocessing dei flussi prima del calcolo delle feature."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def prepare_flows(path: Path) -> pd.DataFrame:
    """Carica i flussi e uniforma tipi e colonne necessarie."""
    flows = pd.read_csv(path)
    required = {"from_address", "to_address", "flow_amount", "time", "transaction_id"}
    missing = required - set(flows.columns)
    if missing:
        raise ValueError(f"colonne mancanti nei flussi: {sorted(missing)}")

    flows["from_address"] = flows["from_address"].astype("string")
    flows["to_address"] = flows["to_address"].astype("string")
    flows["flow_amount"] = pd.to_numeric(flows.flow_amount, errors="coerce").fillna(0.0)
    flows["time"] = pd.to_numeric(flows.time, errors="coerce")
    if "is_coinbase" not in flows:
        flows["is_coinbase"] = False
    flows["is_coinbase"] = flows["is_coinbase"].fillna(False).astype(bool)
    return flows
