"""Scrittura dei report prodotti dal wallet clustering."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def write_split(
    output_dir: Path,
    split: str,
    mapping: pd.DataFrame,
    evidence: pd.DataFrame,
    conflicts: pd.DataFrame | None = None,
) -> None:
    """Scrive mapping, evidenze, conflitti e riepilogo di uno split."""
    # Ogni split ha una directory autonoma per poter confrontare storico e
    # finestra futura senza sovrascrivere i risultati.
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(split_dir / "address_to_wallet.csv", index=False)
    evidence.to_csv(split_dir / "clustering_evidence.csv", index=False)
    if conflicts is not None:
        conflicts.to_json(split_dir / "conflicts.json", orient="records", indent=2)

    summary = {
        "split": split,
        "address_count": len(mapping),
        "wallet_count": int(mapping["wallet_id"].nunique()) if not mapping.empty else 0,
        "evidence_count": len(evidence),
        "conflict_count": len(conflicts) if conflicts is not None else 0,
    }
    (split_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_coinjoin_split(
    output_dir: Path,
    split: str,
    coinjoin: pd.DataFrame,
) -> None:
    """Salva gli score CoinJoin già calcolati dal wallet clustering.

    La role detection usa questi report come feature derivate. Scriverli qui
    evita di rieseguire il detector e garantisce che clustering e role
    detection vedano esattamente gli stessi punteggi.
    """
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    coinjoin.to_csv(split_dir / "coinjoin_scores.csv", index=False)


def write_manifest(
    output_dir: Path,
    database: str | None,
    transaction_ids: list[int],
    fit_ids: list[int],
    evaluation_ids: list[int],
    requested_regular_limit: int,
    start_position: int = 0,
    requested_fit_limit: int | None = None,
    clustering_mode: str = "conservative",
    min_cospend_count: int = 2,
) -> None:
    """Salva la finestra esatta usata per costruire i wallet.

    Il manifest evita che le pipeline successive ricostruiscano una finestra
    simile ma non identica usando query SQL differenti. ``requested_regular_limit``
    conserva il numero di transazioni non-coinbase richieste, mentre ``limit``
    rappresenta il numero totale di transazioni presenti nel manifest.
    """
    manifest = {
        "database": database or "from_env",
        "limit": len(transaction_ids),
        "requested_regular_limit": requested_regular_limit,
        "start_position": start_position,
        "requested_fit_limit": requested_fit_limit if requested_fit_limit is not None else len(fit_ids),
        "fit_limit": len(fit_ids),
        "evaluation_limit": len(evaluation_ids),
        "transaction_ids": transaction_ids,
        "fit_transaction_ids": fit_ids,
        "evaluation_transaction_ids": evaluation_ids,
        # Alias legacy mantenuti per i manifest già consumati da strumenti
        # precedenti alla distinzione fit/evaluation.
        "history_limit": len(fit_ids),
        "analysis_limit": len(evaluation_ids),
        "history_transaction_ids": fit_ids,
        "analysis_transaction_ids": evaluation_ids,
        "clustering_mode": clustering_mode,
        "min_cospend_count": min_cospend_count,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
