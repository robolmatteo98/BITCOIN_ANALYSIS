"""Argomenti della pipeline temporale di role detection base."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Role detection temporale della pipeline base."
    )
    parser.add_argument(
        "--entity", choices=("address", "wallet"), default="address",
        help="entità del grafo: address o wallet (default: address)",
    )
    parser.add_argument(
        "--limit", type=int, default=500,
        help="numero di transazioni nella finestra di analisi (default: 500)",
    )
    parser.add_argument(
        "--history-limit", type=int, default=1000,
        help="numero di transazioni storiche per il training (default: 1000)",
    )
    parser.add_argument(
        "--clusters", type=int, default=4,
        help="numero di cluster (default: 4)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path,
        default=Path("07_reports/unsupervised/role_detection/base/temporal.json"),
        help="report JSON della pipeline temporale",
    )
    parser.add_argument(
        "--graph-output", type=Path,
        default=Path("07_reports/unsupervised/role_detection/base/temporal_graph.png"),
    )
    parser.add_argument(
        "--cluster-output", type=Path,
        default=Path("07_reports/unsupervised/role_detection/base/temporal_clusters.png"),
    )
    return parser.parse_args()
