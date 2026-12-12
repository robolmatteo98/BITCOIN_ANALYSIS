"""Temporal role detection v2: fit edge-aware GAE on the fit window only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_fit, kmeans_predict  # noqa: E402
from kmeans.analysis.cluster_analysis_v2 import assign_roles_v2  # noqa: E402
from role_detection.v1.temporal.report_paths import normalize_graph_mode, split_report_paths, write_split_json  # noqa: E402
from role_detection.v1.shared.data_from_db.coinbase_filter import COINBASE_MODES, apply_coinbase_mode  # noqa: E402
from role_detection.v1.shared.data_from_db.validation import validate_v1_dataset  # noqa: E402

from importlib import import_module  # noqa: E402

_v1_data_from_db = import_module("role_detection.v1.temporal.data_from_db")
aggregate_wallet_graph_inputs = _v1_data_from_db.aggregate_wallet_graph_inputs
load_scoped_features = _v1_data_from_db.load_scoped_features
load_v1_dataset = _v1_data_from_db.load_v1_dataset
load_wallet_manifest = _v1_data_from_db.load_wallet_manifest
from .graph_builder import EDGE_FEATURE_NAMES, build_graph_data  # noqa: E402
from .clustering import (  # noqa: E402
    assign_to_fit_centroids, cluster_size_statistics,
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
    parser.add_argument("--limit", type=int, default=10000, help="dimensione della finestra temporale")
    parser.add_argument(
        "--fit-limit", "--history-limit", dest="fit_limit", type=int, default=8000,
        help="transazioni iniziali della finestra usate per il fit (alias legacy: --history-limit)",
    )
    parser.add_argument("--clusters", type=int, default=None)
    parser.add_argument("--cluster-min", type=int, default=4)
    parser.add_argument("--cluster-max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument(
        "--architecture", choices=("gcn", "gat", "both"), default="both"
    )
    parser.add_argument("--graph-mode", choices=("address", "wallet"), default="address")
    parser.add_argument("--matrix-format", choices=("dense", "sparse"), default="sparse")
    parser.add_argument(
        "--node-features", choices=NODE_FEATURE_MODES, default="rich",
        help="configurazione delle feature nodali da fornire alla GNN",
    )
    parser.add_argument(
        "--coinbase-mode", choices=COINBASE_MODES, default="keep",
        help="gestione delle coinbase: keep, drop_all oppure drop_only",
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
    try:
        manifest = load_wallet_manifest()
    except FileNotFoundError:
        manifest = None
    if manifest is not None:
        manifest_fit_limit = manifest.get(
            "requested_fit_limit", manifest.get("fit_limit", manifest.get("history_limit"))
        )
        manifest_regular_limit = manifest.get("requested_regular_limit", manifest["limit"])
        if (int(manifest_regular_limit), int(manifest_fit_limit)) != (args.limit, args.fit_limit):
            raise ValueError("il manifest wallet non corrisponde a --limit/--fit-limit")
        manifest_transaction_ids = [int(value) for value in manifest["transaction_ids"]]
    all_flows, _ = load_v1_dataset(
        args.database, len(manifest_transaction_ids) if manifest_transaction_ids is not None else args.limit, fit_limit=args.fit_limit,
        include_features=False,
        transaction_ids=manifest_transaction_ids,
    )
    if manifest_transaction_ids is not None:
        fit_ids = [
            int(value)
            for value in manifest.get(
                "fit_transaction_ids"
            ) or manifest["history_transaction_ids"]
        ]
        evaluation_ids = [
            int(value)
            for value in manifest.get(
                "evaluation_transaction_ids"
            ) or manifest["analysis_transaction_ids"]
        ]
    else:
        transaction_ids = sorted(all_flows.transaction_id.dropna().astype(int).unique().tolist())
        fit_ids = transaction_ids[:args.fit_limit]
        evaluation_ids = transaction_ids[args.fit_limit:args.limit]
    if not fit_ids or not evaluation_ids:
        raise ValueError("servono sia transazioni per il fit sia per la valutazione")
    fit_flows = all_flows[all_flows.transaction_id.isin(fit_ids)].copy()
    evaluation_flows = all_flows[all_flows.transaction_id.isin(evaluation_ids)].copy()
    include_wallet = True
    fit_features = load_scoped_features(args.database, fit_ids, fit_flows, "history", include_wallet)
    evaluation_features = load_scoped_features(args.database, evaluation_ids, evaluation_flows, "analysis", include_wallet)
    fit_validation = validate_v1_dataset(fit_flows, fit_features)
    evaluation_validation = validate_v1_dataset(evaluation_flows, evaluation_features)
    fit_flows, fit_features, fit_coinbase_filter = apply_coinbase_mode(
        fit_flows, fit_features, args.coinbase_mode
    )
    evaluation_flows, evaluation_features, evaluation_coinbase_filter = apply_coinbase_mode(
        evaluation_flows, evaluation_features, args.coinbase_mode
    )
    if mode == "wallet":
        fit_flows, fit_features = aggregate_wallet_graph_inputs(fit_flows, fit_features, "history")
        evaluation_flows, evaluation_features = aggregate_wallet_graph_inputs(evaluation_flows, evaluation_features, "analysis")
    fit_data = build_graph_data(
        fit_flows, fit_features, args.seed, mode, args.matrix_format,
        node_feature_mode=args.node_features,
        coinbase_mode=args.coinbase_mode,
    )
    evaluation_data = build_graph_data(
        evaluation_flows,
        evaluation_features,
        args.seed,
        mode,
        args.matrix_format,
        edge_scaler=fit_data.edge_scaler,
        node_feature_mode=args.node_features,
        coinbase_mode=args.coinbase_mode,
    )
    fit_regular = torch.where(~fit_data.coinbase_nodes)[0]
    evaluation_regular = torch.where(~evaluation_data.coinbase_nodes)[0]
    def encode_edge_model(model, graph):
        return model.encode(graph.X, graph.edge_index, graph.edge_attr)

    model_run = train_and_encode_models(
        fit_data, seed=args.seed, train_fn=train_model,
        encode_fn=encode_edge_model, extra_data=evaluation_data,
        architectures=(model_name,),
    )[model_name]
    model = model_run["model"]
    fit_embeddings = model_run["embeddings"]
    evaluation_embeddings = model_run["extra_embeddings"]
    candidate_clusters = (
        [args.clusters]
        if args.clusters is not None
        else list(range(args.cluster_min, args.cluster_max + 1))
    )
    candidates = {}
    sweep_results = []
    for cluster_count in candidate_clusters:
        candidate_assignments, candidate_silhouette = assign_to_fit_centroids(
            fit_embeddings,
            evaluation_embeddings,
            fit_regular,
            evaluation_regular,
            cluster_count,
            int(evaluation_data.coinbase_nodes.sum()),
        )
        candidate_roles = assign_roles_v2(evaluation_data, candidate_assignments)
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
            "fit_limit": args.fit_limit, "evaluation_limit": len(evaluation_ids),
            "fit_transaction_ids": fit_ids, "evaluation_transaction_ids": evaluation_ids,
            "fit_num_nodes": len(fit_data.node_names), "evaluation_num_nodes": len(evaluation_data.node_names),
            "evaluation_num_edges": int(evaluation_data.positive_edges.shape[1]),
            "edge_feature_names": EDGE_FEATURE_NAMES, "clusters": best_clusters,
            "node_feature_mode": args.node_features,
            "coinbase_mode": args.coinbase_mode,
            "node_feature_groups": selected_feature_groups(args.node_features),
            "node_feature_names": fit_data.feature_names,
            "cluster_sweep": sweep_results,
            "min_cluster_fraction": args.min_cluster_fraction,
            "cluster_selection_mode": selection_mode,
            "silhouette_score": float(silhouette),
            "fit_graph_fingerprint": graph_fingerprint(fit_data),
            "evaluation_graph_fingerprint": graph_fingerprint(evaluation_data),
            "edge_scaler_mean": fit_data.edge_scaler.mean.flatten().tolist(),
            "edge_scaler_std": fit_data.edge_scaler.std.flatten().tolist(),
        },
        "evaluation_nodes": evaluation_data.node_names,
        "evaluation_embeddings": evaluation_embeddings.cpu().tolist(),
        "assignments": assignments.tolist(),
        "roles": {str(key): value for key, value in roles.items()},
        "training_reconstruction": evaluate_reconstruction(model, fit_data),
        "evaluation_reconstruction": evaluate_reconstruction(
            model, evaluation_data, evaluation_embeddings
        ),
        "fit_validation": fit_validation,
        "evaluation_validation": evaluation_validation,
        "fit_coinbase_filter": fit_coinbase_filter,
        "evaluation_coinbase_filter": evaluation_coinbase_filter,
    }
    filename = f"temporal_{model_name}{tag}.json"
    paths = split_report_paths("v2", mode, filename)
    write_split_json(report, paths)
    print(
        f"v2 temporale {model_name.upper()}: report salvato in "
        f"{paths['evaluation_window']}"
    )


def main():
    args = parse_args()
    architectures = ("gcn", "gat") if args.architecture == "both" else (args.architecture,)
    for model_name in architectures:
        _run(args, model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
