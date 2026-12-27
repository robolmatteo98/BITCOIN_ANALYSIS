"""Orchestratore unico della pipeline 15_role_detection.

Esegue in sequenza:

    estrazione -> feature opzionali -> pipeline strutturale -> split temporale
    -> grafo storico -> benchmark temporale

Le singole fasi restano implementate nei rispettivi moduli e possono ancora
essere eseguite separatamente per il debugging o per esperimenti mirati.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from wallet_to_wallet.diagnostics import write_wallet_diagnostics
from wallet_to_wallet.transform import transform_csv

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
UNSUPERVISED_ROOT = ROOT / "unsupervised"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--graph-mode",
        choices=["address", "wallet"],
        default="address",
        help="granularità del grafo: address-to-address oppure wallet-to-wallet",
    )
    parser.add_argument("--database", default=None)
    parser.add_argument("--start-id", type=int, default=1)
    parser.add_argument("--limit", type=int, default=30_000)
    parser.add_argument("--betweenness-k", type=int, default=None)
    parser.add_argument(
        "--advanced-topology",
        action="store_true",
        help="aggiunge PageRank, betweenness, k-core, clustering e component size",
    )
    parser.add_argument("--with-behavior-features", action="store_true")
    parser.add_argument("--wallet-map", type=Path, default=None)
    parser.add_argument("--wallet-nodes", type=Path, default=None)
    parser.add_argument("--wallet-summary", type=Path, default=None)
    parser.add_argument(
        "--supercluster-min-size",
        type=int,
        default=10,
        help="dimensione minima di un super-cluster nel report wallet",
    )
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    parser.add_argument(
        "--population",
        choices=["both_endpoints", "all_endpoints"],
        default="both_endpoints",
    )
    parser.add_argument("--include-placebo", action="store_true")
    return parser.parse_args()


def run_stage(label: str, script: Path, *arguments: str) -> None:
    print(f"\n[15_role_detection] {label}")
    subprocess.run(
        [sys.executable, str(script), *arguments], check=True, cwd=PROJECT_ROOT
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    run_dir = output_dir if args.graph_mode == "address" else output_dir / "wallet_to_wallet"
    temporal_dir = run_dir / "temporal"
    split_dir = temporal_dir / "split"
    train_input_dir = temporal_dir / "train_input"
    train_graph_dir = temporal_dir / "train_graph"
    run_dir.mkdir(parents=True, exist_ok=True)

    for name in ("wallet_map", "wallet_nodes", "wallet_summary"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())

    if args.graph_mode == "wallet" and args.wallet_map is None:
        raise ValueError(
            "la modalità wallet richiede --wallet-map con le colonne address,wallet_id"
        )
    if args.supercluster_min_size < 2:
        raise ValueError("supercluster-min-size deve essere almeno 2")

    #####
    ### 1 - ESTRAZIONE DELLA FINESTRA
    #####
    extract_args = [
        "--start-id",
        str(args.start_id),
        "--limit",
        str(args.limit),
        "--output-dir",
        str(run_dir),
    ]

    if args.database is not None:
        extract_args.extend(["--database", args.database])

    run_stage(
        "1/7 estrazione della finestra",
        UNSUPERVISED_ROOT / "data" / "extract_window" / "main.py",
        *extract_args,
    )

    input_dir = run_dir
    if args.graph_mode == "wallet":
        wallet_input_dir = run_dir / "wallet_input"
        transform_csv(
            run_dir / "flows.csv",
            wallet_input_dir / "flows.csv",
            args.wallet_map,
        )
        write_wallet_diagnostics(
            run_dir / "flows.csv",
            wallet_input_dir / "flows.csv",
            args.wallet_map,
            run_dir / "wallet_diagnostics",
            supercluster_min_size=args.supercluster_min_size,
        )
        input_dir = wallet_input_dir

    #####
    ### 2 - FEATURE COMPORTAMENTALI
    #####
    graph_args = [
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(run_dir / "graph"),
    ]
    if args.betweenness_k is not None:
        graph_args.extend(["--betweenness-k", str(args.betweenness_k)])
    if args.advanced_topology:
        graph_args.append("--advanced-topology")
    if args.with_behavior_features:
        feature_args = [
            "--flows",
            str(input_dir / "flows.csv"),
            "--output",
            str(run_dir / "address_behavior_features.csv"),
        ]
        for option, name in (
            ("--wallet-map", "wallet_map"),
            ("--wallet-nodes", "wallet_nodes"),
            ("--wallet-summary", "wallet_summary"),
        ):
            value = getattr(args, name)
            if value is not None:
                feature_args.extend([option, str(value)])

        run_stage(
            "2/7 feature comportamentali",
            UNSUPERVISED_ROOT / "data" / "enrich_address_features" / "main.py",
            *feature_args,
        )
        graph_args.extend(
            [
                "--behavior-features-file",
                str(run_dir / "address_behavior_features.csv"),
            ]
        )

    #####
    ### 3 - COSTRUZIONE GRAFO
    #####
    run_stage(
        "3/7 costruzione del grafo strutturale",
        UNSUPERVISED_ROOT / "data" / "build_address_graph" / "main.py",
        *graph_args,
    )

    #####
    ### 4 - CLUSTERING
    #####
    run_stage(
        "4/7 clustering strutturale",
        UNSUPERVISED_ROOT / "baselines" / "main.py",
        "--input",
        str(run_dir / "graph" / "node_features.csv"),
        "--output-dir",
        str(run_dir / "roles"),
        "--min-k",
        str(args.min_k),
        "--max-k",
        str(args.max_k),
        "--seed",
        str(args.seed),
    )

    #####
    ### 5 - SPLIT
    #####
    run_stage(
        "5/7 split temporale",
        UNSUPERVISED_ROOT / "temporal" / "temporal_split" / "main.py",
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(split_dir),
        "--train-fraction",
        str(args.train_fraction),
    )

    #####
    ### 6 - GRAFO STORICO
    #####
    train_input_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(split_dir / "train_flows.csv", train_input_dir / "flows.csv")

    run_stage(
        "6/7 costruzione del grafo storico",
        UNSUPERVISED_ROOT / "data" / "build_address_graph" / "main.py",
        "--input-dir",
        str(train_input_dir),
        "--output-dir",
        str(train_graph_dir),
        *(["--advanced-topology"] if args.advanced_topology else []),
    )

    #####
    ### 7 - BENCHMARK TEMPORALE
    #####
    benchmark_args = [
        "--train-graph",
        str(train_graph_dir),
        "--train-flows",
        str(split_dir / "train_flows.csv"),
        "--future-flows",
        str(split_dir / "evaluation_flows.csv"),
        "--output-dir",
        str(temporal_dir / "benchmark"),
        "--population",
        args.population,
        "--clusters",
        str(args.clusters),
        "--epochs",
        str(args.epochs),
        "--seeds",
        *[str(seed) for seed in args.seeds],
    ]
    if args.include_placebo:
        benchmark_args.append("--include-placebo")

    run_stage(
        "7/7 benchmark temporale",
        UNSUPERVISED_ROOT / "temporal" / "run_temporal_benchmark" / "main.py",
        *benchmark_args,
    )
    print(f"\n[15_role_detection] pipeline completa: {run_dir}")


if __name__ == "__main__":
    main()
