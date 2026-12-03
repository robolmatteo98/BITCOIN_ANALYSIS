"""Configurazione DB e costanti condivise dal caricamento v1."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg2
from dotenv import find_dotenv, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[5]
REPORTS_ROOT = PROJECT_ROOT / "07_reports"
WALLET_REPORTS_ROOT = REPORTS_ROOT / "wallet_clustering" / "entity_clustering"
PAGERANK_REPORTS_ROOT = REPORTS_ROOT / "pre-processing" / "pagerank"
GRAPH_METRICS_REPORTS_ROOT = REPORTS_ROOT / "pre-processing" / "graph_metrics"
WALLET_MANIFEST_PATH = WALLET_REPORTS_ROOT / "manifest.json"

GRAPH_METRIC_COLUMNS = {
    "hits_hub_score": ("node_metrics.csv", "hub_score"),
    "hits_authority_score": ("node_metrics.csv", "authority_score"),
    "community_size": ("node_metrics.csv", "community_size"),
    "community_conductance": ("node_metrics.csv", "community_conductance"),
    "community_internal_weight": ("node_metrics.csv", "community_internal_weight"),
    "community_boundary_weight": ("node_metrics.csv", "community_boundary_weight"),
    "community_bridge_score": ("node_metrics.csv", "bridge_score"),
    "utxo_spent_count": ("utxo_metrics.csv", "spent_utxo_count"),
    "utxo_mean_lifetime_days": ("utxo_metrics.csv", "mean_lifetime_days"),
    "utxo_median_lifetime_days": ("utxo_metrics.csv", "median_lifetime_days"),
    "utxo_max_lifetime_days": ("utxo_metrics.csv", "max_lifetime_days"),
    "utxo_coin_days_destroyed": ("utxo_metrics.csv", "coin_days_destroyed"),
    "motif_many_to_one_sent": ("motif_metrics.csv", "many_to_one_sent"),
    "motif_one_to_many_sent": ("motif_metrics.csv", "one_to_many_sent"),
    "motif_many_to_many_sent": ("motif_metrics.csv", "many_to_many_sent"),
    "motif_many_to_one_received": ("motif_metrics.csv", "many_to_one_received"),
    "motif_one_to_many_received": ("motif_metrics.csv", "one_to_many_received"),
    "motif_many_to_many_received": ("motif_metrics.csv", "many_to_many_received"),
    "motif_transactions_as_source": ("motif_metrics.csv", "transactions_as_source"),
    "motif_transactions_as_destination": ("motif_metrics.csv", "transactions_as_destination"),
}


def _database_connection(database: str | None = None):
    load_dotenv(find_dotenv() or PROJECT_ROOT / ".env")
    required = ("DB_USER", "DB_PASSWORD", "DB_HOST", "DB_PORT")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"variabili mancanti nel .env: {', '.join(missing)}")

    selected_database = database or os.getenv("DB_NAME")
    if not selected_database:
        raise RuntimeError("specificare database oppure configurare DB_NAME")

    return psycopg2.connect(
        database=selected_database,
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
    )


def _derived_file(reports_root: Path, category: str, filename: str, split: str | None) -> Path:
    """Restituisce il file derivato della partizione richiesta."""
    if split is None:
        return reports_root / "pre-processing" / category / filename
    return reports_root / "pre-processing" / category / split / filename

