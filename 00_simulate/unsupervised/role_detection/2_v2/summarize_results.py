"""Summarize v2 reports by feature configuration and architecture.

Example:
    PYTHONPATH=00_simulate/unsupervised python3 \
      -m role_detection.v2.summarize_results \
      --input-dir 07_reports/unsupervised/role_detection/v2/address_wallet_feature/analysis \
      --pattern 'temporal_*constrained_*.json'
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .stability import pairwise_stability


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="temporal_*.json")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _group_key(report: dict) -> tuple[str, str, str]:
    experiment = report["experiment"]
    return (
        # I report prodotti prima dell'introduzione dell'ablation study non
        # salvavano il modo delle feature; la v2 usava allora ``rich`` come
        # configurazione predefinita.
        experiment.get("node_feature_mode", "rich"),
        experiment["architecture"],
        experiment.get("graph_mode", "unknown"),
    )


def summarize(input_dir: Path, pattern: str) -> dict:
    groups = defaultdict(list)
    files = sorted(input_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"nessun report trovato in {input_dir} con pattern {pattern}")
    for path in files:
        report = json.loads(path.read_text(encoding="utf-8"))
        report["_file"] = str(path)
        groups[_group_key(report)].append(report)

    summary = {"reports": [str(path) for path in files], "groups": []}
    for key, reports in sorted(groups.items()):
        silhouettes = [item["experiment"]["silhouette_score"] for item in reports]
        losses = [item["training_reconstruction"]["loss"] for item in reports]
        accuracies = [item["training_reconstruction"]["accuracy"] for item in reports]
        ambiguous_counts = []
        total_counts = []
        for report in reports:
            roles = list(report.get("roles", {}).values())
            ambiguous_counts.append(sum(role["size"] for role in roles if role["role"] == "ambiguous"))
            total_counts.append(sum(role["size"] for role in roles))
        stability = pairwise_stability(reports) if len(reports) > 1 else {
            "pairwise_comparisons": [], "mean_coassignment_agreement": None,
        }
        summary["groups"].append({
            "node_feature_mode": key[0],
            "architecture": key[1],
            "graph_mode": key[2],
            "num_reports": len(reports),
            "seeds": sorted(report["experiment"]["seed"] for report in reports),
            "silhouette_mean": sum(silhouettes) / len(silhouettes),
            "silhouette_min": min(silhouettes),
            "silhouette_max": max(silhouettes),
            "reconstruction_loss_mean": sum(losses) / len(losses),
            "reconstruction_accuracy_mean": sum(accuracies) / len(accuracies),
            "ambiguous_fraction_mean": sum(
                ambiguous / total for ambiguous, total in zip(ambiguous_counts, total_counts)
            ) / len(total_counts),
            "stability": stability,
        })
    return summary


def main() -> int:
    args = parse_args()
    summary = summarize(args.input_dir, args.pattern)
    payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(f"Riepilogo salvato in: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
