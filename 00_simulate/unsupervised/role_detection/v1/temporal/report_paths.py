"""Percorsi coerenti per i report della role detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPORT_ROOT = Path(__file__).resolve().parents[5] / "07_reports" / "unsupervised" / "role_detection"


def normalize_graph_mode(mode: str) -> str:
    if mode not in {"address", "wallet"}:
        raise ValueError("graph_mode deve essere 'address' oppure 'wallet'")
    return mode


def report_mode(mode: str) -> str:
    return normalize_graph_mode(mode)


def _configuration_root(
    version: str,
    execution_mode: str | None,
    mode: str,
    architecture: str | None = None,
    coinbase_mode: str | None = None,
) -> Path:
    root = REPORT_ROOT / version
    if execution_mode:
        root /= execution_mode
    root /= report_mode(mode)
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
    execution_mode: str | None = None,
    architecture: str | None = None,
    coinbase_mode: str | None = None,
) -> dict[str, Path]:
    root = _configuration_root(
        version, execution_mode, mode, architecture, coinbase_mode
    )
    fit_path = root / "history" / filename
    evaluation_path = root / "analysis" / filename
    return {
        "fit_window": fit_path,
        "evaluation_window": evaluation_path,
        # Alias fisici mantenuti per i consumer legacy.
        "history": fit_path,
        "analysis": evaluation_path,
    }


def analysis_artifact_path(
    version: str,
    mode: str,
    filename: str,
    *,
    execution_mode: str = "temporal",
    architecture: str | None = None,
    coinbase_mode: str | None = None,
) -> Path:
    return _configuration_root(
        version, execution_mode, mode, architecture, coinbase_mode
    ) / "analysis" / filename


def write_split_json(report: dict[str, Any], paths: dict[str, Path]) -> None:
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    for path in set(paths.values()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
