"""Utility per il controllo della casualità."""

from __future__ import annotations

import random

import torch


def set_seed(seed: int = 42) -> None:
    """Imposta il seed dei generatori usati dalla pipeline."""
    random.seed(seed)
    torch.manual_seed(seed)
