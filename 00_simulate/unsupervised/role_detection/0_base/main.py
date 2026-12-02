"""Entry point unico della pipeline base di role detection.

La modalità temporale è quella predefinita. Gli argomenti non riconosciuti da
questo dispatcher vengono inoltrati allo script selezionato, così le opzioni
specifiche di ``run_temporal`` restano definite in un solo punto.

Esempi:

    PYTHONPATH=00_simulate/unsupervised \
      python3 -m role_detection.base.main --mode temporal

    PYTHONPATH=00_simulate/unsupervised \
      python3 -m role_detection.base.main --mode normal
"""

from __future__ import annotations

import argparse
import sys


def _parse_dispatch_args() -> tuple[str, list[str]]:
    parser = argparse.ArgumentParser(
        description="Avvia la role detection base in modalità normal o temporal.",
        add_help=False,
    )
    parser.add_argument(
        "--mode",
        choices=("normal", "temporal"),
        default="temporal",
        help="modalità di esecuzione (default: temporal)",
    )
    args, forwarded_args = parser.parse_known_args()
    return args.mode, forwarded_args


def main() -> int:
    mode, forwarded_args = _parse_dispatch_args()

    # I due runner mantengono la responsabilità dei propri argomenti. Qui
    # cambiamo soltanto sys.argv, rimuovendo --mode prima della delega.
    sys.argv = [sys.argv[0], *forwarded_args]

    if mode == "temporal":
        from .temporal.run_temporal import main as run_main
    else:
        from .normal.run import main as run_main

    result = run_main()
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
