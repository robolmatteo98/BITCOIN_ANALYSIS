"""Entry point della reportistica multi-seed della role detection v1.

L'implementazione della reportistica resta nel runner della v1 normale per
conservare la compatibilità con i comandi già usati.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


_LEGACY_MODULE = (
    Path(__file__).resolve().parents[1] / "normal" / "summarize_results.py"
)
_SPEC = importlib.util.spec_from_file_location("role_detection_v1_summary", _LEGACY_MODULE)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover
    raise ImportError(f"Impossibile caricare {_LEGACY_MODULE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

summarize = _MODULE.summarize


if __name__ == "__main__":
    raise SystemExit(_MODULE.main())

