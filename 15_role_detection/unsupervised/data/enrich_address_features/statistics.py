"""Funzioni statistiche riutilizzabili per le feature comportamentali."""

from __future__ import annotations

import pandas as pd


def safe_stats(values: pd.Series, prefix: str) -> dict[str, float]:
    """Restituisce statistiche numeriche robuste anche per serie vuote."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return {f"{prefix}_{name}": 0.0 for name in ("mean", "median", "min", "max", "std")}
    return {
        f"{prefix}_mean": float(numeric.mean()),
        f"{prefix}_median": float(numeric.median()),
        f"{prefix}_min": float(numeric.min()),
        f"{prefix}_max": float(numeric.max()),
        f"{prefix}_std": float(numeric.std(ddof=0)),
    }
