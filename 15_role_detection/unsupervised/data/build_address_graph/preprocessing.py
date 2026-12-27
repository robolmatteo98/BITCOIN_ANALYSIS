"""Preparazione dei flussi per il grafo address-address."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def prepare_flows(input_dir: Path, flows_file: str) -> pd.DataFrame:
    flows = pd.read_csv(input_dir / flows_file)

    # Gli auto-flussi restano negli aggregati descrittivi, ma non devono creare
    # collegamenti artificiali nella topologia usata dalle metriche del grafo.
    flows = flows.dropna(subset=["from_address", "to_address"]).copy()
    flows["flow_amount"] = pd.to_numeric(flows.flow_amount, errors="coerce").fillna(0.0)
    flows["time"] = pd.to_numeric(flows.time, errors="coerce").fillna(0.0)
    flows.from_address = flows.from_address.astype(str)
    flows.to_address = flows.to_address.astype(str)
    return flows
