"""Calcola feature comportamentali dettagliate per ogni address della finestra."""

from __future__ import annotations
import pandas as pd

from cli import parse_args
from direction import build_direction_features
from preprocessing import prepare_flows
from temporal import build_temporal_features
from wallet import add_wallet_features


def main() -> None:
    args = parse_args()
    flows = prepare_flows(args.flows)
    addresses = sorted(set(flows.from_address.dropna()) | set(flows.to_address.dropna()))

    # quanti autoflussi ha ogni address
    self_counts = flows.loc[flows.from_address == flows.to_address].groupby("from_address").size().to_dict()

    # flussi coinbase: vengono analizzati separatamente perché non hanno un mittente osservabile
    coinbase_flows = flows[flows.is_coinbase & flows.to_address.notna()].copy()

    # quanti flussi ordinari diversi ha ogni address
    nonself = flows[(flows.from_address != flows.to_address) & ~flows.is_coinbase].copy()

    # calcolo delle feature comportamentali degli address
    result = pd.DataFrame({"address": addresses})
    incoming_features = build_direction_features(
        nonself,
        label="in",
        endpoint="to_address",
        counterpart="from_address",
    )
    outgoing_features = build_direction_features(
        nonself,
        label="out",
        endpoint="from_address",
        counterpart="to_address",
    )
    result = result.merge(incoming_features, on="address", how="left")
    result = result.merge(outgoing_features, on="address", how="left")

    result = result.merge(build_temporal_features(nonself), on="address", how="left")

    self_frame = pd.Series(self_counts, name="behavior_self_flow_count").rename_axis("address").reset_index()
    result = result.merge(self_frame, on="address", how="left")

    # calcolo delle coinbase
    coinbase = coinbase_flows.groupby("to_address").agg(
        behavior_coinbase_in_transaction_count=("transaction_id", "nunique"),
        behavior_coinbase_in_volume=("flow_amount", "sum"),
    ).rename_axis("address").reset_index()
    result = result.merge(coinbase, on="address", how="left")

    numeric = result.select_dtypes(include=["number"]).columns
    result[numeric] = result[numeric].fillna(0.0)
    result = add_wallet_features(result, args.wallet_map, args.wallet_nodes, args.wallet_summary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print({
        "addresses": len(result),
        "features": len(result.columns) - 1,
        "output": str(args.output),
        "wallet_features": int(sum(column.startswith("wallet_") for column in result.columns)),
    })


if __name__ == "__main__":
    main()
