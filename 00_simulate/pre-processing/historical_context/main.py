#!/usr/bin/env python3
"""Pre-calcola il contesto storico causale della finestra wallet corrente."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
UNSUPERVISED_ROOT = PROJECT_ROOT / "00_simulate" / "unsupervised"
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from role_detection.v1.temporal.data_from_db import (  # noqa: E402
    load_scoped_features,
    load_v1_dataset,
    load_wallet_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = load_wallet_manifest()
    transaction_ids = [int(value) for value in manifest["transaction_ids"]]
    fit_ids = [int(value) for value in manifest["fit_transaction_ids"]]
    evaluation_ids = [int(value) for value in manifest["evaluation_transaction_ids"]]

    flows, _ = load_v1_dataset(
        args.database,
        limit=len(transaction_ids),
        fit_limit=len(fit_ids),
        include_features=False,
        transaction_ids=transaction_ids,
    )
    split_results = {}
    for split, ids in (("history", fit_ids), ("analysis", evaluation_ids)):
        split_flows = flows[flows["transaction_id"].isin(ids)].copy()
        features = load_scoped_features(
            args.database,
            ids,
            flows=split_flows,
            split=split,
            include_wallet_features=True,
        )
        context_columns = [column for column in features if column.startswith("context_")]
        split_results[split] = {
            "transaction_count": len(ids),
            "flow_count": len(split_flows),
            "address_count": len(features),
            "addresses_with_history": int(features["context_has_history"].sum()),
            "context_feature_count": len(context_columns),
        }

    output_dir = PROJECT_ROOT / "07_reports" / "pre-processing" / "historical_context"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "database": args.database or "from_env",
                "wallet_manifest": str(
                    PROJECT_ROOT
                    / "07_reports"
                    / "wallet_clustering"
                    / "entity_clustering"
                    / "manifest.json"
                ),
                "splits": split_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(split_results, indent=2, ensure_ascii=False))
    print(f"Contesto salvato in: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
