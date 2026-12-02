"""Temporal role detection v2: train edge-aware GAE on history only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_fit, kmeans_predict  # noqa: E402
from kmeans.analysis.cluster_analysis_v2 import assign_roles_v2  # noqa: E402
from role_detection_temporal.report_paths import normalize_graph_mode, split_report_paths, write_split_json  # noqa: E402

from importlib import import_module  # noqa: E402

_v1_data_from_db = import_module("role_detection_temporal.1_v1.data_from_db")
aggregate_wallet_graph_inputs = _v1_data_from_db.aggregate_wallet_graph_inputs
load_scoped_features = _v1_data_from_db.load_scoped_features
load_v1_dataset = _v1_data_from_db.load_v1_dataset
load_wallet_manifest = _v1_data_from_db.load_wallet_manifest
from .graph_builder import EDGE_FEATURE_NAMES, build_graph_data  # noqa: E402
from .clustering import (  # noqa: E402
    assign_to_historical_centroids, cluster_size_statistics,
    select_best_silhouette, summarize_cluster_sizes,
)
from .evaluation import evaluate_reconstruction  # noqa: E402
from .reproducibility import graph_fingerprint, set_seed  # noqa: E402
from .training import train_model  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from .feature_config import (  # noqa: E402
    NODE_FEATURE_MODES,
    selected_feature_groups,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database")
    parser.add_argument("--limit", type=int, default=11000)
    parser.add_argument("--history-limit", type=int, default=10000)
    parser.add_argument("--clusters", type=int, default=None)
    parser.add_argument("--cluster-min", type=int, default=4)
    parser.add_argument("--cluster-max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--graph-mode", choices=("address", "address_wallet_feature", "address_wallet", "wallet"), default="address_wallet_feature")
    parser.add_argument("--matrix-format", choices=("dense", "sparse"), default="sparse")
    parser.add_argument(
        "--node-features", choices=NODE_FEATURE_MODES, default="rich",
        help="configurazione delle feature nodali da fornire alla GNN",
    )
    parser.add_argument(
        "--min-cluster-fraction", type=float, default=0.01,
        help="dimensione minima relativa dei cluster considerati nella scelta di k (default: 1%%)",
    )
    return parser.parse_args()


def _run(args, model_name):
    set_seed(args.seed)
    mode = normalize_graph_mode(args.graph_mode)
    manifest_transaction_ids = None
    if mode == "wallet":
        manifest = load_wallet_manifest()
        if (int(manifest["limit"]), int(manifest["history_limit"])) != (args.limit, args.history_limit):
            raise ValueError("il manifest wallet non corrisponde a --limit/--history-limit")
        manifest_transaction_ids = [int(value) for value in manifest["transaction_ids"]]
    all_flows, _ = load_v1_dataset(
        args.database, args.limit, history_limit=args.history_limit,
        include_features=False,
        transaction_ids=manifest_transaction_ids,
    )
    if manifest_transaction_ids is not None:
        history_ids = [int(value) for value in manifest["history_transaction_ids"]]
        analysis_ids = [int(value) for value in manifest["analysis_transaction_ids"]]
    else:
        transaction_ids = sorted(all_flows.transaction_id.dropna().astype(int).unique().tolist())
        history_ids = transaction_ids[:args.history_limit]
        analysis_ids = transaction_ids[args.history_limit:args.limit]
    if not history_ids or not analysis_ids:
        raise ValueError("servono sia transazioni storiche sia transazioni di analisi")
    history_flows = all_flows[all_flows.transaction_id.isin(history_ids)].copy()
    analysis_flows = all_flows[all_flows.transaction_id.isin(analysis_ids)].copy()
    include_wallet = mode != "address"
    history_features = load_scoped_features(args.database, history_ids, history_flows, "history", include_wallet)
    analysis_features = load_scoped_features(args.database, analysis_ids, analysis_flows, "analysis", include_wallet)
    if mode == "wallet":
        history_flows, history_features = aggregate_wallet_graph_inputs(history_flows, history_features, "history")
        analysis_flows, analysis_features = aggregate_wallet_graph_inputs(analysis_flows, analysis_features, "analysis")
    history_data = build_graph_data(
        history_flows, history_features, args.seed, mode, args.matrix_format,
        node_feature_mode=args.node_features,
    )
    analysis_data = build_graph_data(
        analysis_flows,
        analysis_features,
        args.seed,
        mode,
        args.matrix_format,
        edge_scaler=history_data.edge_scaler,
        node_feature_mode=args.node_features,
    )
    history_regular = torch.where(~history_data.coinbase_nodes)[0]
    analysis_regular = torch.where(~analysis_data.coinbase_nodes)[0]
    def encode_edge_model(model, graph):
        return model.encode(graph.X, graph.edge_index, graph.edge_attr)

    model_run = train_and_encode_models(
        history_data, seed=args.seed, train_fn=train_model,
        encode_fn=encode_edge_model, extra_data=analysis_data,
        architectures=(model_name,),
    )[model_name]
    model = model_run["model"]
    history_embeddings = model_run["embeddings"]
    analysis_embeddings = model_run["extra_embeddings"]
    candidate_clusters = (
        [args.clusters]
        if args.clusters is not None
        else list(range(args.cluster_min, args.cluster_max + 1))
    )
    candidates = {}
    sweep_results = []
    for cluster_count in candidate_clusters:
        candidate_assignments, candidate_silhouette = assign_to_historical_centroids(
            history_embeddings,
            analysis_embeddings,
            history_regular,
            analysis_regular,
            cluster_count,
            int(analysis_data.coinbase_nodes.sum()),
        )
        candidate_roles = assign_roles_v2(analysis_data, candidate_assignments)
        candidates[cluster_count] = (candidate_assignments, candidate_roles)
        size_stats = cluster_size_statistics(candidate_assignments)
        sweep_results.append({
            "clusters": cluster_count,
            "silhouette_score": float(candidate_silhouette),
            "cluster_sizes": summarize_cluster_sizes(candidate_assignments),
            **size_stats,
            "valid_for_size_constraint": (
                size_stats["min_cluster_fraction"] >= args.min_cluster_fraction
            ),
            "roles": {
                str(cluster_id): result["role"]
                for cluster_id, result in candidate_roles.items()
            },
        })

    best_result, selection_mode = select_best_silhouette(
        sweep_results, min_cluster_fraction=args.min_cluster_fraction
    )
    best_clusters = best_result["clusters"]
    assignments, roles = candidates[best_clusters]
    silhouette = best_result["silhouette_score"]
    tag = f"_{args.run_tag}" if args.run_tag else ""
    report = {
        "experiment": {
            "version": "v2_edge_features", "mode": "temporal", "seed": args.seed,
            "architecture": model_name, "graph_mode": mode,
            "history_limit": args.history_limit, "analysis_limit": len(analysis_ids),
            "history_transaction_ids": history_ids, "analysis_transaction_ids": analysis_ids,
            "history_num_nodes": len(history_data.node_names), "analysis_num_nodes": len(analysis_data.node_names),
            "analysis_num_edges": int(analysis_data.positive_edges.shape[1]),
            "edge_feature_names": EDGE_FEATURE_NAMES, "clusters": best_clusters,
            "node_feature_mode": args.node_features,
            "node_feature_groups": selected_feature_groups(args.node_features),
            "node_feature_names": history_data.feature_names,
            "cluster_sweep": sweep_results,
            "min_cluster_fraction": args.min_cluster_fraction,
            "cluster_selection_mode": selection_mode,
            "silhouette_score": float(silhouette),
            "history_graph_fingerprint": graph_fingerprint(history_data),
            "analysis_graph_fingerprint": graph_fingerprint(analysis_data),
            "edge_scaler_mean": history_data.edge_scaler.mean.flatten().tolist(),
            "edge_scaler_std": history_data.edge_scaler.std.flatten().tolist(),
        },
        "analysis_nodes": analysis_data.node_names,
        "analysis_embeddings": analysis_embeddings.cpu().tolist(),
        "assignments": assignments.tolist(),
        "roles": {str(key): value for key, value in roles.items()},
        "training_reconstruction": evaluate_reconstruction(model, history_data),
    }
    filename = f"temporal_{model_name}{tag}.json"
    paths = split_report_paths("v2", mode, filename)
    write_split_json(report, paths)
    print(f"v2 temporale {model_name.upper()}: report salvato in {paths['analysis']}")


def main():
    args = parse_args()
    model_gcn = "gcn"
    model_gat = "gat"
    for model_name in (model_gcn, model_gat):
        _run(args, model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
