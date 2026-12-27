"""Configurazione della riga di comando per l'estrazione."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estrae una finestra di flussi direttamente da PostgreSQL, senza manifest."
    )
    parser.add_argument("--database", default=None)
    parser.add_argument("--start-id", type=int, default=1)
    parser.add_argument("--limit", type=int, default=30000)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.start_id < 1 or args.limit < 1:
        raise ValueError("start-id e limit devono essere positivi")
    return args
