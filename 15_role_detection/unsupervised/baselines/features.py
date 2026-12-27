"""Preparazione delle feature per il clustering strutturale."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler


def prepare_features(frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    # vengono tolti gli indentificatori e mantenute solo le colonne numeriche
    names = [
        column
        for column in frame.columns
        if column not in {"address", "wallet_id"}
        and not column.endswith(("_first_time", "_last_time"))
        and pd.api.types.is_numeric_dtype(frame[column])
    ]

    raw = frame[names].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float) # pulisce il risultati se infinito

    # applica una trasformazione logaritmica che riduce l'effetto dei valori troppo grandi
    transformed = np.sign(raw) * np.log1p(np.abs(raw))

    # normalizzazione
    values = RobustScaler().fit_transform(transformed)
    return names, values
