"""Estrae una finestra di flussi direttamente da PostgreSQL, senza manifest."""

from __future__ import annotations

import json

import pandas as pd

from cli import parse_args
from database import database_connection
from query import WINDOW_QUERY


def main() -> None:
    args = parse_args()

    # La finestra è definita sugli ID delle transazioni, non sui flussi:
    # questo evita di contare più volte una transazione con molti output.
    with database_connection(args.database) as connection:
        flows = pd.read_sql_query(
            WINDOW_QUERY,
            connection,
            params=(args.start_id, args.limit),
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    flows.to_csv(args.output_dir / "flows.csv", index=False)

    # tutti gli address presenti
    addresses = (
        pd.unique(pd.concat([flows.from_address, flows.to_address]).dropna()).size
        if not flows.empty else 0
    )
    metadata = {
        "start_id": args.start_id,
        "requested_transaction_limit": args.limit,
        "transaction_count": int(flows.transaction_id.nunique()) if not flows.empty else 0,
        "flow_count": int(len(flows)),
        "address_count": int(addresses),
    }
    (args.output_dir / "window_manifest.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
