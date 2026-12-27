"""Logica di suddivisione temporale dei flussi."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

def load_flows(input_dir: Path) -> pd.DataFrame:
    flows = pd.read_csv(input_dir / "flows.csv")
    flows["time"] = pd.to_numeric(flows["time"], errors="coerce")
    return flows

# calcola il train_fraction % dei timestamp e divide in train e eval
def split_flows(flows: pd.DataFrame, train_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    cutoff = float(flows["time"].quantile(train_fraction))
    train = flows[flows["time"] <= cutoff].copy()
    evaluation = flows[flows["time"] > cutoff].copy()
    return train, evaluation, cutoff


def build_report(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    train_fraction: float,
    cutoff: float,
) -> dict:
    return {
        "train_fraction": train_fraction,
        "cutoff_timestamp": cutoff,
        "train_transactions": int(train.transaction_id.nunique()),
        "evaluation_transactions": int(evaluation.transaction_id.nunique()),
        "train_flows": len(train),
        "evaluation_flows": len(evaluation),
    }
