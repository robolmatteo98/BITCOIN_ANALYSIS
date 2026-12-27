"""Configurazione della riga di comando del benchmark temporale."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confronto temporale comune tra baseline, GNN standard e GNN role-aware."
    )
    parser.add_argument("--train-graph", type=Path, required=True)
    parser.add_argument("--train-flows", type=Path, required=True)
    parser.add_argument("--future-flows", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--population", choices=["both_endpoints", "all_endpoints"], default="both_endpoints")
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--ema-alpha", type=float, default=0.2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    parser.add_argument("--include-placebo", action="store_true")
    return parser.parse_args()
