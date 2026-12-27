"""Connessione al database PostgreSQL."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg2
from dotenv import find_dotenv, load_dotenv


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def database_connection(database: str | None = None):
    load_dotenv(find_dotenv() or REPOSITORY_ROOT / ".env")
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
