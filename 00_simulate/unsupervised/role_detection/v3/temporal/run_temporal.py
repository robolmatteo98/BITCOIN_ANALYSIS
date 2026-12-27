"""Esegue la v3 bipartita separando fit window ed evaluation window."""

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
from measure_algo import silhouette_score  # noqa: E402
from role_detection.v1.shared.data_from_db.coinbase_filter import COINBASE_MODES, apply_coinbase_mode  # noqa: E402
from role_detection.v1.shared.data_from_db.validation import validate_v1_dataset  # noqa: E402
from role_detection.v1.temporal.report_paths import split_report_paths, write_split_json  # noqa: E402
from role_detection.v3.shared.evaluation import encode, evaluate_reconstruction  # noqa: E402
from role_detection.v3.shared.graph_builder import build_bipartite_graph  # noqa: E402
from role_detection.v3.shared.training import train_model  # noqa: E402
from role_detection.v1.temporal.data_from_db import (  # noqa: E402
    aggregate_wallet_graph_inputs, load_scoped_features, load_v1_dataset,
    load_wallet_manifest,
)
from role_detection.v1.shared.feature_config import NODE_FEATURE_MODES, selected_feature_groups  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=None)
    parser.add_argument("--limit", type=int, default=10000, help="dimensione della finestra temporale")
    parser.add_argument(
        "--fit-limit", "--history-limit", dest="fit_limit", type=int, default=8000,
        help="transazioni iniziali della finestra usate per il fit (alias legacy: --history-limit)",
    )
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--graph-mode", choices=("address", "wallet"), default="address")
    parser.add_argument("--node-features", choices=NODE_FEATURE_MODES, default="light")
    parser.add_argument("--pooling", choices=("mean", "sum", "attention"), default="mean")
    parser.add_argument("--coinbase-mode", choices=COINBASE_MODES, default="keep")
    return parser.parse_args(argv)


def _load_periods(args):
    manifest_ids = None
    manifest = None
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
        manifest_ids = [int(value) for value in manifest["transaction_ids"]]
    all_flows, _ = load_v1_dataset(
        args.database, len(manifest_ids) if manifest_ids is not None else args.limit, fit_limit=args.fit_limit,
        include_features=False, transaction_ids=manifest_ids,
    )
    if manifest is not None:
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
        transaction_ids = sorted(all_flows["transaction_id"].dropna().astype(int).unique().tolist())
        fit_ids = transaction_ids[:args.fit_limit]
        evaluation_ids = transaction_ids[args.fit_limit:args.limit]
    if not fit_ids or not evaluation_ids:
        raise ValueError("servono sia transazioni per il fit sia per la valutazione")
    fit_flows = all_flows[all_flows["transaction_id"].isin(fit_ids)].copy()
    evaluation_flows = all_flows[all_flows["transaction_id"].isin(evaluation_ids)].copy()
    fit_features = load_scoped_features(args.database, fit_ids, fit_flows, "history", True)
    evaluation_features = load_scoped_features(args.database, evaluation_ids, evaluation_flows, "analysis", True)
    return fit_ids, evaluation_ids, fit_flows, evaluation_flows, fit_features, evaluation_features


def main(argv=None) -> int:
    args = parse_args(argv)
    fit_ids, evaluation_ids, fit_flows, evaluation_flows, fit_features, evaluation_features = _load_periods(args)
    fit_validation = validate_v1_dataset(fit_flows, fit_features)
    evaluation_validation = validate_v1_dataset(evaluation_flows, evaluation_features)
    fit_flows, fit_features, fit_filter = apply_coinbase_mode(fit_flows, fit_features, args.coinbase_mode)
    evaluation_flows, evaluation_features, evaluation_filter = apply_coinbase_mode(evaluation_flows, evaluation_features, args.coinbase_mode)
    if args.graph_mode == "wallet":
        fit_flows, fit_features = aggregate_wallet_graph_inputs(fit_flows, fit_features, split="history")
        evaluation_flows, evaluation_features = aggregate_wallet_graph_inputs(evaluation_flows, evaluation_features, split="analysis")
    fit_data = build_bipartite_graph(fit_flows, fit_features, args.seed, args.node_features, args.coinbase_mode)
    evaluation_data = build_bipartite_graph(evaluation_flows, evaluation_features, args.seed, args.node_features, args.coinbase_mode)
    model = train_model(fit_data, seed=args.seed, aggregation=args.pooling)
    fit_embeddings = encode(model, fit_data)
    evaluation_embeddings = encode(model, evaluation_data)
    fit_regular = torch.where(~fit_data.coinbase_addresses)[0]
    evaluation_regular = torch.where(~evaluation_data.coinbase_addresses)[0]
    regular_clusters = args.clusters - 1 if int(evaluation_data.coinbase_addresses.sum()) else args.clusters
    if regular_clusters < 1 or regular_clusters > len(fit_regular):
        raise ValueError("numero di cluster incompatibile con gli address storici")
    _, centroids = kmeans_fit(fit_embeddings[0][fit_regular], n_clusters=regular_clusters)
    assignments = torch.full((len(evaluation_data.address_names),), -1, dtype=torch.long)
    assignments[evaluation_regular] = kmeans_predict(evaluation_embeddings[0][evaluation_regular], centroids)
    roles = assign_roles_v2(evaluation_data, assignments)
    silhouette = silhouette_score(evaluation_embeddings[0], assignments)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    filename = f"temporal_mpnn_bipartite_coinbase_{args.coinbase_mode}{tag}.json"
    paths = split_report_paths("v3", args.graph_mode, filename)
    report = {
        "experiment": {
            "version": "v3_bipartite_address_transaction", "mode": "temporal",
            "seed": args.seed, "graph_mode": args.graph_mode,
            "fit_limit": args.fit_limit, "evaluation_limit": len(evaluation_ids),
            "fit_transaction_ids": fit_ids, "evaluation_transaction_ids": evaluation_ids,
            "architecture": "bipartite_mpnn", "node_feature_mode": args.node_features,
            "pooling": args.pooling,
            "node_feature_groups": selected_feature_groups(args.node_features),
            "node_feature_names": fit_data.address_feature_names,
            "transaction_feature_names": fit_data.transaction_feature_names,
            "coinbase_mode": args.coinbase_mode, "clusters": args.clusters,
            "fit_num_address_nodes": len(fit_data.address_names),
            "evaluation_num_address_nodes": len(evaluation_data.address_names),
            "evaluation_num_transaction_nodes": len(evaluation_data.transaction_names),
            "silhouette_score": float(silhouette),
        },
        "fit_validation": fit_validation, "evaluation_validation": evaluation_validation,
        "fit_coinbase_filter": fit_filter, "evaluation_coinbase_filter": evaluation_filter,
        "fit_reconstruction": evaluate_reconstruction(model, fit_data, fit_embeddings),
        "evaluation_reconstruction": evaluate_reconstruction(model, evaluation_data, evaluation_embeddings),
        "evaluation_nodes": evaluation_data.address_names,
        "evaluation_transaction_nodes": evaluation_data.transaction_names,
        "evaluation_embeddings": evaluation_embeddings[0].detach().cpu().tolist(),
        "assignments": assignments.tolist(),
        "roles": {str(key): value for key, value in roles.items()},
    }
    write_split_json(report, paths)
    print(f"Report v3 temporal salvato in: {paths['evaluation_window']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
