"""Entry point esplicito per la pipeline wallet-to-wallet."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import main  # noqa: E402


if __name__ == "__main__":
    if "--graph-mode" not in sys.argv:
        sys.argv[1:1] = ["--graph-mode", "wallet"]
    main()

