"""Run role detection v2 with aggregated directed edge features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_assignments  # noqa: E402
from kmeans.analysis.cluster_analysis_v1 import describe_v1_clusters  # noqa: E402
from kmeans.analysis.cluster_analysis_v2 import assign_roles_v2  # noqa: E402
from kmeans.print_graph import plot_clustered_graph, plot_embedding_clusters  # noqa: E402
from measure_algo import silhouette_score  # noqa: E402
from role_detection.report_paths import (  # noqa: E402
    analysis_artifact_path, normalize_graph_mode, split_report_paths, write_split_json,
)

from .graph_builder import EDGE_FEATURE_NAMES, build_graph_data  # noqa: E402
from .feature_config import (  # noqa: E402
    NODE_FEATURE_MODES,
    selected_feature_groups,
)
from .evaluation import evaluate_reconstruction  # noqa: E402
from .reproducibility import graph_fingerprint, set_seed  # noqa: E402
from .training import train_model  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from importlib import import_module  # noqa: E402

_v1_data_from_db = import_module("role_detection.1_v1.data_from_db")
aggregate_wallet_graph_inputs = _v1_data_from_db.aggregate_wallet_graph_inputs
load_v1_dataset = _v1_data_from_db.load_v1_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--history-limit", type=int, default=1000)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument(
        "--architecture", choices=("gcn", "gat", "both"), default="both",
    )
    parser.add_argument(
        "--graph-mode", choices=("address", "address_wallet_feature", "address_wallet", "wallet"),
        default="address_wallet_feature",
    )
    parser.add_argument("--matrix-format", choices=("dense", "sparse"), default="sparse")
    parser.add_argument(
        "--node-features", choices=NODE_FEATURE_MODES, default="rich",
        help="configurazione delle feature nodali da fornire alla GNN",
    )
    return parser.parse_args()


def _run(args, architecture: str) -> None:
    set_seed(args.seed)
    mode = normalize_graph_mode(args.graph_mode)
    flows, features = load_v1_dataset(
        args.database, args.limit, history_limit=args.history_limit,
        include_wallet_features=mode != "address",
    )
    if mode == "wallet":
        flows, features = aggregate_wallet_graph_inputs(flows, features, split="analysis")
    data = build_graph_data(
        flows, features, seed=args.seed, graph_mode=mode,
        matrix_format=args.matrix_format,
        node_feature_mode=args.node_features,
    )
    coinbase_count = int(data.coinbase_nodes.sum())
    regular_indices = torch.where(~data.coinbase_nodes)[0]
    regular_clusters = args.clusters - 1 if coinbase_count else args.clusters
    if regular_clusters < 1 or regular_clusters > len(regular_indices):
        raise ValueError("numero di cluster incompatibile con i nodi non coinbase")

    print(f"\n===== Role detection v2 {architecture.upper()} =====")
    print(f"Nodi: {len(data.node_names)} | archi: {data.positive_edges.shape[1]}")
    print(f"Feature edge: {', '.join(EDGE_FEATURE_NAMES)}")
    def encode_edge_model(model, graph):
        return model.encode(graph.X, graph.edge_index, graph.edge_attr)

    model_run = train_and_encode_models(
        data, seed=args.seed, train_fn=train_model,
        encode_fn=encode_edge_model, architectures=(architecture,),
    )[architecture]
    model = model_run["model"]
    embeddings = model_run["embeddings"]
    reconstruction = evaluate_reconstruction(model, data)

    assignments = torch.full((len(data.node_names),), -1, dtype=torch.long)
    if len(regular_indices):
        assignments[regular_indices] = kmeans_assignments(
            embeddings[regular_indices], n_clusters=regular_clusters
        )
    silhouette = silhouette_score(embeddings, assignments)
    roles = assign_roles_v2(data, assignments)
    describe_v1_clusters(data, assignments)

    tag = f"_{args.run_tag}" if args.run_tag else ""
    filename = f"report_{architecture}{tag}.json"
    paths = split_report_paths("v2", mode, filename)
    report = {
        "experiment": {
            "version": "v2_edge_features", "database": args.database or "from_env",
            "seed": args.seed, "architecture": architecture,
            "graph_mode": mode, "matrix_format": args.matrix_format,
            "node_feature_mode": args.node_features,
            "node_feature_groups": selected_feature_groups(args.node_features),
            "node_feature_names": data.feature_names,
            "history_limit": args.history_limit, "limit": args.limit,
            "clusters": args.clusters, "num_nodes": len(data.node_names),
            "num_edges": int(data.positive_edges.shape[1]),
            "node_feature_names": data.feature_names,
            "edge_feature_names": EDGE_FEATURE_NAMES,
            "embedding_dim": int(embeddings.shape[1]),
            "silhouette_score": float(silhouette),
            "graph_fingerprint": graph_fingerprint(data),
            "edge_scaler_mean": data.edge_scaler.mean.flatten().tolist(),
            "edge_scaler_std": data.edge_scaler.std.flatten().tolist(),
        },
        "training_reconstruction": reconstruction,
        "nodes": data.node_names,
        "embeddings": embeddings.cpu().tolist(),
        "assignments": assignments.tolist(),
        "roles": {str(key): value for key, value in roles.items()},
    }
    write_split_json(report, paths)
    print(f"Report salvati in: {paths['analysis']}")


def main() -> int:
    args = parse_args()
    architectures = ("gcn", "gat") if args.architecture == "both" else (args.architecture,)
    for architecture in architectures:
        _run(args, architecture)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
