"""Configurazione della riga di comando per l'arricchimento degli address."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcola feature comportamentali dettagliate per ogni address della finestra."
    )
    parser.add_argument("--flows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wallet-map", type=Path, default=None)
    parser.add_argument("--wallet-nodes", type=Path, default=None)
    parser.add_argument("--wallet-summary", type=Path, default=None)
    return parser.parse_args()
