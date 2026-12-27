"""Feature temporali degli address."""

from __future__ import annotations

import pandas as pd


def build_temporal_features(nonself: pd.DataFrame) -> pd.DataFrame:
    """Calcola attività, durata e tempi medi tra eventi per address."""
    events = pd.concat([
        nonself[["from_address", "time"]].rename(columns={"from_address": "address"}),
        nonself[["to_address", "time"]].rename(columns={"to_address": "address"}),
    ]).dropna(subset=["time"]).sort_values(["address", "time"])
    events["interarrival_seconds"] = events.groupby("address").time.diff()
    temporal = events.groupby("address").agg(
        behavior_active_days=("time", lambda values: int((values // 86400).nunique())),
        behavior_first_time=("time", "min"),
        behavior_last_time=("time", "max"),
        behavior_interarrival_mean_seconds=("interarrival_seconds", "mean"),
        behavior_interarrival_median_seconds=("interarrival_seconds", "median"),
    ).reset_index()
    temporal["behavior_activity_span_days"] = (
        temporal.behavior_last_time - temporal.behavior_first_time
    ) / 86400.0
    return temporal
