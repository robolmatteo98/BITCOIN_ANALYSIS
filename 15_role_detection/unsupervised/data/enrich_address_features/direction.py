"""Feature aggregate di ingresso e uscita."""

from __future__ import annotations

import pandas as pd


def build_direction_features(
    nonself: pd.DataFrame,
    label: str,
    endpoint: str,
    counterpart: str,
) -> pd.DataFrame:
    """Costruisce le feature di ingresso o di uscita per ogni address."""
    grouped = nonself.groupby(endpoint, sort=False)
    aggregate = grouped.agg(
        amount_mean=("flow_amount", "mean"),
        amount_median=("flow_amount", "median"),
        amount_min=("flow_amount", "min"),
        amount_max=("flow_amount", "max"),
        amount_std=("flow_amount", "std"),
        mean_tx_sources=("tx_sources", "mean"),
        mean_tx_destinations=("tx_destinations", "mean"),
    ).rename_axis("address").reset_index()
    aggregate = aggregate.rename(
        columns={
            column: f"behavior_{label}_{column}"
            for column in aggregate.columns
            if column != "address"
        }
    )
    motif_counts = (
        nonself.groupby([endpoint, "motif"], sort=False)
        .transaction_id.nunique()
        .unstack(fill_value=0)
        .reset_index()
    )
    motif_columns = [
        motif
        for motif in ("many_to_one", "one_to_many", "many_to_many")
        if motif in motif_counts.columns
    ]
    motif_counts = motif_counts[[endpoint, *motif_columns]]
    motif_counts = motif_counts.rename(
        columns={
            endpoint: "address",
            **{
                motif: f"behavior_{label}_{motif}_transactions"
                for motif in ("many_to_one", "one_to_many", "many_to_many")
            },
        }
    )
    return aggregate.merge(motif_counts, on="address", how="left")
