"""Argomenti CLI della role detection v1 in modalità normale."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path


_feature_config = import_module("role_detection.2_v2.feature_config")
NODE_FEATURE_MODES = _feature_config.NODE_FEATURE_MODES
select_node_features = _feature_config.select_node_features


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
        "--run-tag", default=None,
        help="suffisso aggiuntivo per separare report di esecuzioni diverse",
    )
    parser.add_argument(
        "--graph-mode",
        choices=("address", "address_wallet_feature", "address_wallet", "wallet"),
        default="address_wallet_feature",
        help=(
            "grafo address, address con feature wallet oppure wallet "
            "(default: address_wallet_feature)"
        ),
    )
    parser.add_argument(
        "--architecture", choices=("gcn", "gat", "both"), default="both",
        help="encoder da usare; both esegue GCN e GAT (default: both)",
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
    return parser.parse_args(argv)
