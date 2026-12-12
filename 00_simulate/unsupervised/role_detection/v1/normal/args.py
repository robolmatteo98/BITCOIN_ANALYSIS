"""Argomenti CLI della role detection v1 in modalità normale."""

from __future__ import annotations

import argparse
from pathlib import Path

from .feature_config import NODE_FEATURE_MODES, select_node_features
from .data_from_db.coinbase_filter import COINBASE_MODES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Costruisce e interpreta gli argomenti del runner normale v1."""
    parser = argparse.ArgumentParser(
        description="Esegue la role detection v1 usando feature aggregate dal database."
    )
    parser.add_argument(
        "--limit", type=int, default=1000,
        help="numero di transazioni da caricare (default: 1000)",
    )
    parser.add_argument(
        "--clusters", type=int, default=4,
        help="numero di cluster K-Means (default: 4)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test-ratio", type=float, default=0.2,
        help="frazione degli archi riservata al test (default: 0.2)",
    )
    parser.add_argument(
        "--run-tag", default=None,
        help="suffisso aggiuntivo per separare report di esecuzioni diverse",
    )
    parser.add_argument(
        "--graph-mode",
        choices=("address", "wallet"),
        default="address",
        help="grafo address arricchito con feature wallet oppure wallet (default: address)",
    )
    parser.add_argument(
        "--architecture",
        choices=("gcn", "gat", "graphsage", "both"),
        default="both",
        help="encoder da usare; both esegue tutte le architetture (default: both)",
    )
    parser.add_argument(
        "--matrix-format", choices=("dense", "sparse"), default="sparse",
        help="formato della matrice di propagazione (default: sparse)",
    )
    parser.add_argument(
        "--node-features", choices=NODE_FEATURE_MODES, default="rich",
        help="configurazione delle feature nodali da fornire alla GNN",
    )
    parser.add_argument(
        "--coinbase-mode", choices=COINBASE_MODES, default="keep",
        help=(
            "gestione delle coinbase: keep, drop_all oppure drop_only "
            "(default: keep)"
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="override opzionale del report normale",
    )
    parser.add_argument(
        "--graph-output", type=Path, default=None,
        help="PNG del grafo colorato per cluster",
    )
    parser.add_argument(
        "--cluster-output", type=Path, default=None,
        help="PNG della proiezione 2D degli embedding clusterizzati",
    )
    parser.add_argument(
        "--plots", action="store_true",
        help="genera i grafici del grafo e degli embedding",
    )
    return parser.parse_args(argv)
