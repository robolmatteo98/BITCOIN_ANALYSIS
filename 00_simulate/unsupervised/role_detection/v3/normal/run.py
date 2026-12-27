"""Esegue la role detection v3 sul grafo bipartito address--transaction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_assignments  # noqa: E402
from kmeans.analysis.cluster_analysis_v2 import assign_roles_v2  # noqa: E402
from measure_algo import silhouette_score  # noqa: E402
from role_detection.report_paths import normal_report_path, write_json  # noqa: E402
from role_detection.v1.normal.data_from_db import (  # noqa: E402
    apply_coinbase_mode, load_v1_dataset, validate_v1_dataset,
)
from role_detection.v1.shared.data_from_db.coinbase_filter import COINBASE_MODES  # noqa: E402
from role_detection.v1.shared.feature_config import NODE_FEATURE_MODES, selected_feature_groups  # noqa: E402
from role_detection.v3.shared.evaluation import encode, evaluate_reconstruction  # noqa: E402
from role_detection.v3.shared.graph_builder import build_bipartite_graph  # noqa: E402
from role_detection.v3.shared.training import train_model  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=None)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--node-features", choices=NODE_FEATURE_MODES, default="light")
    parser.add_argument("--pooling", choices=("mean", "sum", "attention"), default="mean")
    parser.add_argument("--coinbase-mode", choices=COINBASE_MODES, default="keep")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.limit < 1 or args.clusters < 1:
        raise ValueError("limit e clusters devono essere positivi")
    flows, features = load_v1_dataset(
        database=args.database, limit=args.limit, include_wallet_features=True
    )
    raw_validation = validate_v1_dataset(flows, features)
    flows, features, coinbase_filter = apply_coinbase_mode(
        flows, features, args.coinbase_mode
    )
    data = build_bipartite_graph(
        flows, features, seed=args.seed,
        node_feature_mode=args.node_features,
        coinbase_mode=args.coinbase_mode,
    )
    model = train_model(data, seed=args.seed, aggregation=args.pooling)
    address_embeddings, transaction_embeddings = encode(model, data)
    regular = torch.where(~data.coinbase_addresses)[0]
    regular_clusters = args.clusters - 1 if int(data.coinbase_addresses.sum()) else args.clusters
    if regular_clusters < 1 or regular_clusters > len(regular):
        raise ValueError("numero di cluster incompatibile con gli address non coinbase")
    assignments = torch.full((len(data.address_names),), -1, dtype=torch.long)
    assignments[regular] = kmeans_assignments(
        address_embeddings[regular], n_clusters=regular_clusters
    )
    roles = assign_roles_v2(data, assignments)
    silhouette = silhouette_score(address_embeddings, assignments)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    report_path = args.output or normal_report_path(
        "v3", "address", f"report_mpnn_bipartite_coinbase_{args.coinbase_mode}{tag}.json"
    )
    report = {
        "experiment": {
            "version": "v3_bipartite_address_transaction",
            "mode": "normal",
            "database": args.database or "from_env",
            "limit": args.limit,
            "seed": args.seed,
            "architecture": "bipartite_mpnn",
            "pooling": args.pooling,
            "node_feature_mode": args.node_features,
            "node_feature_groups": selected_feature_groups(args.node_features),
            "node_feature_names": data.address_feature_names,
            "transaction_feature_names": data.transaction_feature_names,
            "edge_feature_names": [
                "relation_total_amount", "relation_flow_count",
                "relation_first_seen_days", "relation_last_seen_days",
                "relation_duration_days",
            ],
            "coinbase_mode": args.coinbase_mode,
            "clusters": args.clusters,
            "num_address_nodes": len(data.address_names),
            "num_transaction_nodes": len(data.transaction_names),
            "num_address_transaction_edges": int(data.positive_pairs.shape[1]),
            "embedding_dim": int(address_embeddings.shape[1]),
            "silhouette_score": float(silhouette),
        },
        "data_validation": raw_validation,
        "coinbase_filter": coinbase_filter,
        "reconstruction": evaluate_reconstruction(
            model, data, (address_embeddings, transaction_embeddings)
        ),
        "address_nodes": data.address_names,
        "transaction_nodes": data.transaction_names,
        "address_embeddings": address_embeddings.detach().cpu().tolist(),
        "transaction_embeddings": transaction_embeddings.detach().cpu().tolist(),
        "assignments": assignments.tolist(),
        "roles": {str(key): value for key, value in roles.items()},
    }
    write_json(report, report_path)
    print(f"Report v3 salvato in: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
