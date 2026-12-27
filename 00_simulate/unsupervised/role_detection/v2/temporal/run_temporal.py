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
    select_best_silhouette, summarize_cluster_sizes, validation_score_for_k,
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
    parser.add_argument(
        "--clusters", type=int, default=None,
        help="numero di cluster regolari; se omesso viene valutato l'intervallo configurato",
    )
    parser.add_argument("--cluster-min", type=int, default=4)
    parser.add_argument("--cluster-max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument(
        "--architecture", choices=("gcn", "gat", "graphsage", "mpnn", "both"), default="both"
    )
    parser.add_argument("--mpnn-aggregation", choices=("sum", "mean", "attention"), default="mean")
    parser.add_argument("--mpnn-residual", action="store_true")
    parser.add_argument("--mpnn-gru", action="store_true")
    parser.add_argument(
        "--cluster-method", choices=("kmeans", "gmm"), default="kmeans",
        help="algoritmo per apprendere i cluster regolari",
    )
    parser.add_argument(
        "--gmm-covariance-type", choices=("full", "tied", "diag", "spherical"),
        default="full", help="forma della covarianza usata da GMM",
    )
    parser.add_argument(
        "--gmm-reg-covar", type=float, default=1e-6,
        help="regolarizzazione minima della covarianza GMM",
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
    parser.add_argument(
        "--validation-fraction", type=float, default=0.2,
        help="frazione finale del fit usata per validare la scelta di k",
    )
    parser.add_argument(
        "--silhouette-sample-size", type=int, default=2048,
        help="numero massimo di embedding campionati per la silhouette",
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

    def train_edge_model(data, architecture):
        return train_model(
            data,
            architecture=architecture,
            mpnn_aggregation=args.mpnn_aggregation,
            mpnn_residual=args.mpnn_residual,
            mpnn_gru=args.mpnn_gru,
        )

    model_run = train_and_encode_models(
        fit_data, seed=args.seed, train_fn=train_edge_model,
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
    candidate_probabilities = {}
    sweep_results = []
    for cluster_count in candidate_clusters:
        (
            candidate_assignments,
            fit_quality,
            evaluation_quality,
            fit_cluster_sizes,
            evaluation_probabilities,
        ) = assign_to_fit_centroids(
            fit_embeddings,
            evaluation_embeddings,
            fit_regular,
            evaluation_regular,
            cluster_count,
            seed=args.seed,
            silhouette_sample_size=args.silhouette_sample_size,
            cluster_method=args.cluster_method,
            gmm_covariance_type=args.gmm_covariance_type,
            gmm_reg_covar=args.gmm_reg_covar,
        )
        validation_quality, validation_cluster_sizes = validation_score_for_k(
            fit_embeddings,
            fit_regular,
            cluster_count,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            silhouette_sample_size=args.silhouette_sample_size,
            cluster_method=args.cluster_method,
            gmm_covariance_type=args.gmm_covariance_type,
            gmm_reg_covar=args.gmm_reg_covar,
        )
        candidate_roles = assign_roles_v2(evaluation_data, candidate_assignments)
        candidates[cluster_count] = (candidate_assignments, candidate_roles)
        candidate_probabilities[cluster_count] = evaluation_probabilities
        fit_size_stats = cluster_size_statistics(
            torch.tensor(
                [int(cluster_id) for cluster_id, size in fit_cluster_sizes.items()
                 for _ in range(size)]
            )
        )
        evaluation_size_stats = cluster_size_statistics(candidate_assignments)
        validation_size_stats = cluster_size_statistics(
            torch.tensor(
                [int(cluster_id) for cluster_id, size in validation_cluster_sizes.items()
                 for _ in range(size)]
            )
        )
        sweep_results.append({
            "clusters": cluster_count,
            "fit_silhouette_score": float(fit_quality["silhouette"]),
            "evaluation_silhouette_score": float(evaluation_quality["silhouette"]),
            "validation_silhouette_score": float(validation_quality["silhouette"]),
            "silhouette_score": float(evaluation_quality["silhouette"]),
            "fit_metrics": fit_quality,
            "evaluation_metrics": evaluation_quality,
            "validation_metrics": validation_quality,
            "gmm_evaluation_probabilities": (
                evaluation_probabilities.tolist()
                if evaluation_probabilities is not None else None
            ),
            "cluster_sizes": summarize_cluster_sizes(candidate_assignments),
            "fit_cluster_sizes": fit_cluster_sizes,
            "fit_min_cluster_size": fit_size_stats["min_cluster_size"],
            "fit_min_cluster_fraction": fit_size_stats["min_cluster_fraction"],
            "fit_num_clusters": fit_size_stats["num_clusters"],
            "evaluation_min_cluster_size": evaluation_size_stats["min_cluster_size"],
            "evaluation_min_cluster_fraction": evaluation_size_stats["min_cluster_fraction"],
            "evaluation_num_clusters": evaluation_size_stats["num_clusters"],
            "validation_cluster_sizes": validation_cluster_sizes,
            "validation_min_cluster_size": validation_size_stats["min_cluster_size"],
            "validation_min_cluster_fraction": validation_size_stats["min_cluster_fraction"],
            "validation_num_clusters": validation_size_stats["num_clusters"],
            # Keep the legacy fields, but base selection validity on the
            # internal temporal validation window.
            "min_cluster_size": validation_size_stats["min_cluster_size"],
            "min_cluster_fraction": validation_size_stats["min_cluster_fraction"],
            "num_clusters": validation_size_stats["num_clusters"],
            "selection_min_cluster_fraction": validation_size_stats["min_cluster_fraction"],
            "validation_cluster_count_matches_requested": (
                validation_size_stats["num_clusters"] == cluster_count
            ),
            "valid_for_size_constraint": (
                validation_size_stats["min_cluster_fraction"] >= args.min_cluster_fraction
                and validation_size_stats["num_clusters"] == cluster_count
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
    selected_probabilities = candidate_probabilities[best_clusters]
    silhouette = best_result["evaluation_silhouette_score"]
    fit_silhouette = best_result["fit_silhouette_score"]
    tag = f"_{args.run_tag}" if args.run_tag else ""
    report = {
        "experiment": {
            "version": "v2_edge_features", "mode": "temporal", "seed": args.seed,
            "cluster_method": args.cluster_method,
            "mpnn_aggregation": args.mpnn_aggregation,
            "mpnn_residual": args.mpnn_residual,
            "mpnn_gru": args.mpnn_gru,
            "gmm_covariance_type": args.gmm_covariance_type,
            "gmm_reg_covar": args.gmm_reg_covar,
            "architecture": model_name, "graph_mode": mode,
            "fit_limit": args.fit_limit, "evaluation_limit": len(evaluation_ids),
            "fit_transaction_ids": fit_ids, "evaluation_transaction_ids": evaluation_ids,
            "fit_num_nodes": len(fit_data.node_names), "evaluation_num_nodes": len(evaluation_data.node_names),
            "evaluation_num_edges": int(evaluation_data.positive_edges.shape[1]),
            "edge_feature_names": EDGE_FEATURE_NAMES,
            "clusters": best_clusters,
            "regular_clusters": best_clusters,
            "coinbase_group_separate": True,
            "node_feature_mode": args.node_features,
            "coinbase_mode": args.coinbase_mode,
            "node_feature_groups": selected_feature_groups(args.node_features, mode),
            "node_feature_names": fit_data.feature_names,
            "cluster_sweep": sweep_results,
            "min_cluster_fraction": args.min_cluster_fraction,
            "validation_fraction": args.validation_fraction,
            "silhouette_sample_size": args.silhouette_sample_size,
            "cluster_selection_mode": (
                "fixed_k" if args.clusters is not None else selection_mode
            ),
            "cluster_selection_silhouette": float(best_result["fit_silhouette_score"]),
            "cluster_selection_validation_silhouette": float(
                best_result["validation_silhouette_score"]
            ),
            "selected_cluster_valid_for_size_constraint": bool(
                best_result["valid_for_size_constraint"]
            ),
            "evaluation_silhouette_score": float(silhouette),
            "silhouette_score": float(silhouette),
            "fit_graph_fingerprint": graph_fingerprint(fit_data),
            "evaluation_graph_fingerprint": graph_fingerprint(evaluation_data),
            "edge_scaler_mean": fit_data.edge_scaler.mean.flatten().tolist(),
            "edge_scaler_std": fit_data.edge_scaler.std.flatten().tolist(),
        },
        "evaluation_nodes": evaluation_data.node_names,
        "evaluation_embeddings": evaluation_embeddings.cpu().tolist(),
        "assignments": assignments.tolist(),
        "evaluation_cluster_probabilities": (
            selected_probabilities.tolist()
            if selected_probabilities is not None else None
        ),
        "roles": {str(key): value for key, value in roles.items()},
        "training_reconstruction": evaluate_reconstruction(model, fit_data),
        "evaluation_reconstruction": evaluate_reconstruction(
            model, evaluation_data, evaluation_embeddings
        ),
        "training_loss": getattr(model, "training_loss", []),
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
    architectures = ("gcn", "gat", "graphsage", "mpnn") if args.architecture == "both" else (args.architecture,)
    for model_name in architectures:
        _run(args, model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
