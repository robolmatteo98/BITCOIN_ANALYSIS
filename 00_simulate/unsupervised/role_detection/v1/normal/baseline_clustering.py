"""Baseline non neurali per il clustering degli embedding nodali."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_assignments  # noqa: E402
from kmeans.analysis.cluster_analysis_v1 import assign_roles  # noqa: E402
from measure_algo import silhouette_score  # noqa: E402
from role_detection.utils.random_utils import set_seed  # noqa: E402

from .args import select_node_features  # noqa: E402
from .data_from_db import apply_coinbase_mode, load_v1_dataset  # noqa: E402
from .graph_builder import build_graph_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confronta K-Means diretto e PCA + K-Means sulle feature nodali."
    )
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph-mode", choices=("address", "wallet"), default="address")
    parser.add_argument("--node-features", default="light")
    parser.add_argument("--coinbase-mode", default="drop_only")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _cluster(embeddings: torch.Tensor, data, coinbase_mask: torch.Tensor, clusters: int, sample_size: int) -> dict:
    regular_embeddings = embeddings[~coinbase_mask]
    regular_clusters = clusters - 1 if coinbase_mask.any() else clusters
    regular_assignments = kmeans_assignments(
        regular_embeddings, n_clusters=regular_clusters
    )
    assignments = torch.full(
        (len(embeddings),), -1 if coinbase_mask.any() else 0, dtype=torch.long
    )
    if coinbase_mask.any():
        assignments[~coinbase_mask] = regular_assignments
    else:
        assignments = regular_assignments

    roles = assign_roles(data, assignments)
    return {
        "cluster_sizes": {
            str(cluster_id): int((assignments == cluster_id).sum())
            for cluster_id in sorted(set(assignments.tolist()))
        },
        "silhouette_all_sampled": silhouette_score(
            embeddings, assignments, sample_size=sample_size
        ),
        "silhouette_regular_sampled": silhouette_score(
            regular_embeddings, assignments[~coinbase_mask], sample_size=sample_size
        ),
        "roles": roles,
    }


def _feature_diagnostics(values: torch.Tensor, names: list[str]) -> dict:
    """Calcola statistiche compatte e correlazioni sulle feature trasformate."""
    diagnostics = {}
    for index, name in enumerate(names):
        column = values[:, index]
        diagnostics[name] = {
            "mean": float(column.mean()),
            "std": float(column.std(unbiased=False)),
            "min": float(column.min()),
            "max": float(column.max()),
            "zero_fraction": float((column == 0).float().mean()),
        }

    correlation = torch.corrcoef(values.T)
    pairs = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            value = float(correlation[left, right])
            if value == value:
                pairs.append((abs(value), value, names[left], names[right]))
    pairs.sort(reverse=True)
    return {
        "statistics": diagnostics,
        "top_absolute_correlations": [
            {"feature_a": left, "feature_b": right, "correlation": value}
            for _, value, left, right in pairs[:20]
        ],
    }


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    flows, features = load_v1_dataset(
        limit=args.limit,
        include_wallet_features=True,
    )
    flows, features, coinbase_filter = apply_coinbase_mode(
        flows, features, args.coinbase_mode
    )
    data = build_graph_data(
        flows,
        features,
        seed=args.seed,
        graph_mode=args.graph_mode,
        matrix_format="sparse",
    )
    data.role_feature_names = list(data.feature_names)
    selected_features = select_node_features(data.feature_names, args.node_features)
    selected_indices = [data.feature_names.index(name) for name in selected_features]
    data.X = data.X[:, selected_indices]
    data.feature_names = selected_features
    raw_selected = data.role_features[:, selected_indices]

    coinbase_mask = data.coinbase_nodes
    direct = _cluster(data.X, data, coinbase_mask, args.clusters, args.sample_size)

    pca_result = None
    try:
        from sklearn.decomposition import PCA

        components = min(8, data.X.shape[1], (~coinbase_mask).sum().item())
        pca = PCA(n_components=components, random_state=args.seed)
        transformed_regular = torch.tensor(
            pca.fit_transform(data.X[~coinbase_mask].numpy()), dtype=torch.float32
        )
        transformed = torch.zeros(
            (len(data.X), components), dtype=torch.float32
        )
        transformed[~coinbase_mask] = transformed_regular
        pca_result = _cluster(
            transformed, data, coinbase_mask, args.clusters, args.sample_size
        )
        pca_result["components"] = components
        pca_result["explained_variance_ratio_sum"] = float(
            pca.explained_variance_ratio_.sum()
        )
    except ImportError:
        pca_result = {"available": False}

    output = {
        "experiment": {
            "mode": "baseline_clustering",
            "limit": args.limit,
            "seed": args.seed,
            "graph_mode": args.graph_mode,
            "node_feature_mode": args.node_features,
            "coinbase_mode": args.coinbase_mode,
            "clusters": args.clusters,
            "feature_names": selected_features,
            "num_nodes": len(data.node_names),
            "num_edges": int(data.positive_edges.shape[1]),
            "sample_size": args.sample_size,
        },
        "coinbase_filter": coinbase_filter,
        "feature_diagnostics": _feature_diagnostics(raw_selected, selected_features),
        "direct_kmeans": direct,
        "pca_kmeans": pca_result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Baseline salvata in: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
