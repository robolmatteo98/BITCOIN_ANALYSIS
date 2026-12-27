"""Configurazione della riga di comando per la costruzione del grafo."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Costruisce il grafo address-address e feature strutturali dalla finestra."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--flows-file", default="flows.csv")
    parser.add_argument("--behavior-features-file", type=Path, default=None)
    parser.add_argument(
        "--advanced-topology",
        action="store_true",
        help="calcola anche PageRank, betweenness, k-core, clustering e component size",
    )
    parser.add_argument(
        "--betweenness-k",
        type=int,
        default=None,
        help="numero di sorgenti campionate per la betweenness; None usa il calcolo esatto",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()
