"""Esegue la role detection v2: v1 per i nodi, feature aggiuntive sugli archi."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_assignments  # noqa: E402
from kmeans.analysis.cluster_analysis_v1 import describe_v1_clusters  # noqa: E402
from kmeans.analysis.cluster_analysis_v2 import assign_roles_v2  # noqa: E402
from kmeans.print_graph import plot_clustered_graph, plot_embedding_clusters  # noqa: E402
from measure_algo import silhouette_score  # noqa: E402
from role_detection.report_paths import normal_report_path, write_json  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from role_detection.v1.normal.data_from_db import (  # noqa: E402
    aggregate_wallet_graph_inputs,
    apply_coinbase_mode,
    load_v1_dataset,
    validate_v1_dataset,
)
from role_detection.v1.shared.data_from_db.coinbase_filter import COINBASE_MODES  # noqa: E402
from role_detection.v1.shared.feature_config import NODE_FEATURE_MODES, selected_feature_groups  # noqa: E402
from role_detection.v2.shared.evaluation import (  # noqa: E402
    build_train_edge_graph,
    evaluate_reconstruction,
    split_edges,
)
from role_detection.v2.shared.graph_builder import EDGE_FEATURE_NAMES, build_graph_data  # noqa: E402
from role_detection.v2.shared.reproducibility import graph_fingerprint, set_seed  # noqa: E402
from role_detection.v2.shared.training import train_model  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=None)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--architecture", choices=("gcn", "gat", "graphsage", "mpnn", "both"), default="both")
    parser.add_argument("--mpnn-aggregation", choices=("sum", "mean", "attention"), default="mean")
    parser.add_argument("--mpnn-residual", action="store_true")
    parser.add_argument("--mpnn-gru", action="store_true")
    parser.add_argument("--graph-mode", choices=("address", "wallet"), default="address")
    parser.add_argument("--matrix-format", choices=("dense", "sparse"), default="sparse")
    parser.add_argument("--node-features", choices=NODE_FEATURE_MODES, default="rich")
    parser.add_argument("--coinbase-mode", choices=COINBASE_MODES, default="keep")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--graph-output", type=Path, default=None)
    parser.add_argument("--cluster-output", type=Path, default=None)
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args(argv)


def _build_v2_data(args: argparse.Namespace):
    flows, features = load_v1_dataset(
        database=args.database,
        limit=args.limit,
        include_wallet_features=True,
    )
    raw_validation = validate_v1_dataset(flows, features)
    flows, features, coinbase_filter = apply_coinbase_mode(
        flows, features, args.coinbase_mode
    )
    wallet_diagnostics = None
    if args.graph_mode == "wallet":
        flows, features = aggregate_wallet_graph_inputs(
            flows, features, split="analysis"
        )
    data = build_graph_data(
        flows,
        features,
        seed=args.seed,
        graph_mode=args.graph_mode,
        matrix_format=args.matrix_format,
        node_feature_mode=args.node_features,
        coinbase_mode=args.coinbase_mode,
    )
    data_validation = validate_v1_dataset(flows, features)
    return data, raw_validation, data_validation, coinbase_filter, wallet_diagnostics


def _run(args: argparse.Namespace, architecture: str) -> None:
    set_seed(args.seed)
    if args.limit < 1 or args.clusters < 1:
        raise ValueError("limit e clusters devono essere positivi")
    (
        data, raw_validation, data_validation,
        coinbase_filter, wallet_diagnostics,
    ) = _build_v2_data(args)
    coinbase_count = int(data.coinbase_nodes.sum())
    regular_indices = torch.where(~data.coinbase_nodes)[0]
    # Il gruppo coinbase-like è separato e non viene contato tra i cluster
    # regolari richiesti dall'utente.
    regular_clusters = args.clusters
    if regular_clusters < 1 or regular_clusters > len(regular_indices):
        raise ValueError("numero di cluster incompatibile con i nodi non coinbase")

    train_data, test_data, edge_split = split_edges(
        data, seed=args.seed, test_ratio=args.test_ratio
    )
    train_data = build_train_edge_graph(data, train_data)
    inference_data = replace(
        data,
        edge_index=train_data.edge_index,
        edge_attr=train_data.edge_attr,
    )

    print(f"\n===== Role detection v2 {architecture.upper()} =====")
    print(f"Nodi: {len(data.node_names)} | archi: {data.positive_edges.shape[1]}")
    print(f"Feature nodali: {', '.join(data.feature_names)}")
    print(f"Feature edge: {', '.join(EDGE_FEATURE_NAMES)}")

    def encode_edge_model(model, graph):
        return model.encode(graph.X, graph.edge_index, graph.edge_attr)

    def train_edge_model(data, architecture):
        return train_model(
            data,
            architecture=architecture,
            mpnn_aggregation=args.mpnn_aggregation,
            mpnn_residual=args.mpnn_residual,
            mpnn_gru=args.mpnn_gru,
        )

    model_run = train_and_encode_models(
        train_data,
        seed=args.seed,
        train_fn=train_edge_model,
        extra_data=inference_data,
        encode_fn=encode_edge_model,
        architectures=(architecture,),
    )[architecture]
    model = model_run["model"]
    train_embeddings = model_run["embeddings"]
    embeddings = model_run["extra_embeddings"]
    train_metrics = evaluate_reconstruction(model, train_data, train_embeddings)
    test_metrics = evaluate_reconstruction(model, test_data, embeddings)

    assignments = torch.full((len(data.node_names),), -1, dtype=torch.long)
    if len(regular_indices):
        assignments[regular_indices] = kmeans_assignments(
            embeddings[regular_indices], n_clusters=regular_clusters, seed=args.seed
        )
    # Il gruppo -1 identifica i nodi coinbase-like e non è un cluster ottenuto
    # da K-Means: non deve quindi contribuire alla silhouette dei cluster
    # regolari.
    silhouette = (
        silhouette_score(embeddings[regular_indices], assignments[regular_indices])
        if len(regular_indices) > 1
        else 0.0
    )
    roles = assign_roles_v2(data, assignments)
    describe_v1_clusters(data, assignments)

    if args.plots:
        suffix = f"_{architecture}_coinbase_{args.coinbase_mode}"
        graph_output = args.graph_output or normal_report_path("v2", args.graph_mode, f"graph{suffix}.png")
        cluster_output = args.cluster_output or normal_report_path("v2", args.graph_mode, f"clusters{suffix}.png")
        if args.graph_output is not None:
            graph_output = args.graph_output.with_name(f"{args.graph_output.stem}{suffix}{args.graph_output.suffix}")
        if args.cluster_output is not None:
            cluster_output = args.cluster_output.with_name(f"{args.cluster_output.stem}{suffix}{args.cluster_output.suffix}")
        plot_clustered_graph(data, assignments, graph_output, title="Role detection v2 - grafo clusterizzato", seed=args.seed)
        plot_embedding_clusters(embeddings, assignments, cluster_output, title="Role detection v2 - cluster degli embedding")

    tag = f"_{args.run_tag}" if args.run_tag else ""
    suffix = f"_{architecture}_coinbase_{args.coinbase_mode}{tag}"
    report_path = normal_report_path("v2", args.graph_mode, f"report{suffix}.json")
    if args.output is not None:
        report_path = args.output.with_name(
            f"{args.output.stem}{suffix}{args.output.suffix}"
        )
    report = {
        "experiment": {
            "version": "v2_edge_features",
            "mode": "normal",
            "database": args.database or "from_env",
            "limit": args.limit,
            "seed": args.seed,
            "architecture": architecture,
            "mpnn_aggregation": args.mpnn_aggregation,
            "mpnn_residual": args.mpnn_residual,
            "mpnn_gru": args.mpnn_gru,
            "graph_mode": args.graph_mode,
            "matrix_format": args.matrix_format,
            "node_feature_mode": args.node_features,
            "node_feature_groups": selected_feature_groups(args.node_features, args.graph_mode),
            "node_feature_names": data.feature_names,
            "coinbase_mode": args.coinbase_mode,
            "clusters": args.clusters,
            "regular_clusters": args.clusters,
            "coinbase_group_separate": True,
            "num_nodes": len(data.node_names),
            "num_edges": int(data.positive_edges.shape[1]),
            "edge_feature_names": EDGE_FEATURE_NAMES,
            "embedding_dim": int(embeddings.shape[1]),
            "silhouette_score": float(silhouette),
            "edge_split": edge_split,
            "graph_fingerprint": graph_fingerprint(data),
            "edge_scaler_mean": data.edge_scaler.mean.flatten().tolist(),
            "edge_scaler_std": data.edge_scaler.std.flatten().tolist(),
        },
        "data_validation": raw_validation,
        "data_validation_after_coinbase": data_validation,
        "coinbase_filter": coinbase_filter,
        "wallet_graph": wallet_diagnostics,
        "training_reconstruction": train_metrics,
        "test_reconstruction": test_metrics,
        "nodes": data.node_names,
        "embeddings": embeddings.detach().cpu().tolist(),
        "assignments": assignments.tolist(),
        "roles": {str(key): value for key, value in roles.items()},
    }
    write_json(report, report_path)
    print(f"Report salvato in: {report_path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    architectures = ("gcn", "gat", "graphsage", "mpnn") if args.architecture == "both" else (args.architecture,)
    for architecture in architectures:
        _run(args, architecture)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
