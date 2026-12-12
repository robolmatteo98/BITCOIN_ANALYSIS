"""Analizza la sensibilità del clustering al numero di cluster."""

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
from measure_algo import silhouette_score  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Costruisce gli argomenti della sensibilità al numero di cluster."""
    parser = argparse.ArgumentParser(
        description="Ripete K-Means sugli embedding già salvati."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-clusters", type=int, default=2)
    parser.add_argument("--max-clusters", type=int, default=6)
    parser.add_argument(
        "--sample-size", type=int, default=5000,
        help="numero massimo di embedding usati per la silhouette",
    )
    parser.add_argument(
        "--min-cluster-size", type=int, default=100,
        help="dimensione minima richiesta per un cluster ordinario",
    )
    return parser.parse_args()


def _cluster_sizes(assignments: torch.Tensor) -> dict[str, int]:
    return {
        str(cluster_id): int((assignments == cluster_id).sum())
        for cluster_id in sorted(set(assignments.tolist()))
    }


def main() -> int:
    args = parse_args()
    if args.min_clusters < 2 or args.max_clusters < args.min_clusters:
        raise ValueError("intervallo di cluster non valido")

    report = json.loads(args.report.read_text(encoding="utf-8"))
    embeddings = torch.tensor(report["embeddings"], dtype=torch.float32)
    original_assignments = torch.tensor(report["assignments"], dtype=torch.long)
    coinbase_mask = original_assignments == -1
    regular_embeddings = embeddings[~coinbase_mask]
    has_coinbase_cluster = bool(coinbase_mask.any())

    results = []
    for total_clusters in range(args.min_clusters, args.max_clusters + 1):
        regular_clusters = (
            total_clusters - 1 if has_coinbase_cluster else total_clusters
        )
        if regular_clusters < 1 or regular_clusters > len(regular_embeddings):
            continue

        regular_assignments = kmeans_assignments(
            regular_embeddings, n_clusters=regular_clusters
        )
        assignments = torch.full(
            (len(embeddings),), -1 if has_coinbase_cluster else 0,
            dtype=torch.long,
        )
        if has_coinbase_cluster:
            assignments[~coinbase_mask] = regular_assignments
        else:
            assignments = regular_assignments

        regular_only = assignments[~coinbase_mask]
        cluster_sizes = _cluster_sizes(assignments)
        regular_sizes = {
            cluster_id: size
            for cluster_id, size in cluster_sizes.items()
            if cluster_id != "-1"
        }
        results.append({
            "total_clusters": total_clusters,
            "regular_clusters": regular_clusters,
            "cluster_sizes": cluster_sizes,
            "small_regular_clusters": {
                cluster_id: size
                for cluster_id, size in regular_sizes.items()
                if size < args.min_cluster_size
            },
            "passes_min_cluster_size": all(
                size >= args.min_cluster_size for size in regular_sizes.values()
            ),
            "silhouette_all_sampled": silhouette_score(
                embeddings, assignments, sample_size=args.sample_size
            ),
            "silhouette_regular_sampled": silhouette_score(
                regular_embeddings, regular_only, sample_size=args.sample_size
            ),
        })

    output = {
        "source_report": str(args.report),
        "architecture": report["experiment"].get("architecture"),
        "coinbase_mode": report["experiment"].get("coinbase_mode"),
        "node_count": int(len(embeddings)),
        "coinbase_node_count": int(coinbase_mask.sum()),
        "sample_size": args.sample_size,
        "min_cluster_size": args.min_cluster_size,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Analisi salvata in: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
