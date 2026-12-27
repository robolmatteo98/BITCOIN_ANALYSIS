"""Trasformazioni numeriche condivise."""

from __future__ import annotations

import numpy as np
import pandas as pd


def numeric_frame(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    raw = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    return np.sign(raw) * np.log1p(np.abs(raw))
