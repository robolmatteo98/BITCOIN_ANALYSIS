"""Confronto temporale comune tra baseline, GNN standard e GNN role-aware."""

from __future__ import annotations

import json

import pandas as pd

from cli import parse_args
from data import prepare_benchmark_data
from experiments import run_role_aware_gnn, run_standard_gnn, run_structural
from reporting import build_metadata
from training import MINIMAL_FEATURES, seed_everything


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(MINIMAL_FEATURES)
    data = prepare_benchmark_data(
        args.train_graph,
        args.train_flows,
        args.future_flows,
        feature_names,
        args.population,
    )

    rows = []
    training_config = {
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "ema_alpha": args.ema_alpha,
        "min_delta": args.min_delta,
    }
    for seed in args.seeds:
        seed_everything(seed)
        seed_dir = args.output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        rows.extend(run_structural(data, seed_dir, seed, args.clusters, feature_names))
        rows.extend(run_standard_gnn(data, seed_dir, seed, args.clusters, args.epochs, training_config))
        rows.extend(run_role_aware_gnn(
            data,
            seed_dir,
            seed,
            args.clusters,
            args.epochs,
            feature_names,
            args.include_placebo,
            training_config,
        ))

    pd.DataFrame(rows).to_csv(args.output_dir / "temporal_benchmark_summary.csv", index=False)
    metadata = build_metadata(args, data)
    (args.output_dir / "temporal_benchmark_manifest.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
