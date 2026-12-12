"""Percorsi coerenti per i report della role detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPORT_ROOT = Path(__file__).resolve().parents[3] / "07_reports" / "unsupervised" / "role_detection"

def _configuration_root(
    version: str,
    execution_mode: str | None,
    graph_mode: str,
    architecture: str | None = None,
    coinbase_mode: str | None = None,
) -> Path:
    root = REPORT_ROOT / version
    if execution_mode:
        root /= execution_mode
    root /= graph_mode
    if architecture:
        root /= architecture
    if coinbase_mode:
        root /= coinbase_mode
    return root


def split_report_paths(
    version: str,
    mode: str,
    filename: str,
    *,
    execution_mode: str = "temporal",
    architecture: str | None = None,
    coinbase_mode: str | None = None,
) -> dict[str, Path]:
    root = _configuration_root(
        version, execution_mode, mode, architecture, coinbase_mode
    )
    return {"history": root / "history" / filename, "analysis": root / "analysis" / filename}


def normal_report_path(
    version: str,
    mode: str,
    filename: str,
    *,
    execution_mode: str | None = None,
    architecture: str | None = None,
    coinbase_mode: str | None = None,
) -> Path:
    """Percorso di un report prodotto su un unico campione completo."""
    return _configuration_root(
        version, execution_mode, mode, architecture, coinbase_mode
    ) / filename

def write_split_json(report: dict[str, Any], paths: dict[str, Path]) -> None:
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")

def write_json(report: dict[str, Any], path: Path) -> None:
    """Scrive un solo report per la modalità normale, senza split temporali."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
