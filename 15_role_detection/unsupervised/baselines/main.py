"""Baseline non supervisionata per ruoli strutturali."""

from __future__ import annotations

import json

import pandas as pd

from cli import parse_args
from clustering import fit_labels, select_k
from density import run_hdbscan
from features import prepare_features


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)
    names, values = prepare_features(frame)
    selected, sweep = select_k(
        values,
        min_k=args.min_k,
        max_k=args.max_k,
        seed=args.seed,
    )
    labels = fit_labels(values, selected["k"], args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"address": frame.address, "cluster": labels}).to_csv(
        args.output_dir / "assignments.csv", index=False
    )
    report = {
        "selected": selected,
        "sweep": sweep,
        "features": names,
    }
    (args.output_dir / "clustering_report.json").write_text(json.dumps(report, indent=2))

    if not args.skip_hdbscan:
        hdbscan_labels, hdbscan_report = run_hdbscan(
            values,
            min_cluster_size=args.hdbscan_min_cluster_size,
            min_samples=args.hdbscan_min_samples,
        )
        pd.DataFrame({
            "address": frame.address,
            "cluster": hdbscan_labels,
        }).to_csv(args.output_dir / "hdbscan_assignments.csv", index=False)
        hdbscan_report["features"] = names
        (args.output_dir / "hdbscan_report.json").write_text(
            json.dumps(hdbscan_report, indent=2)
        )
        print(json.dumps(hdbscan_report, indent=2))

    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
