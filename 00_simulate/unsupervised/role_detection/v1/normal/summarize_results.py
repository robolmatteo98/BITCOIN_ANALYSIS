"""Riassume gli esperimenti multi-seed della role detection v1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable


METRICS = (
    ("silhouette", ("experiment", "silhouette_score")),
    ("train_roc_auc", ("training_reconstruction", "roc_auc")),
    ("train_average_precision", ("training_reconstruction", "average_precision")),
    ("test_roc_auc", ("test_reconstruction", "roc_auc")),
    ("test_average_precision", ("test_reconstruction", "average_precision")),
    ("test_accuracy", ("test_reconstruction", "accuracy")),
)

FINAL_MARKERS = ("coinbase_keep_keep_", "coinbase_drop_only_drop_only_")


def _read_metric(report: dict[str, Any], path: tuple[str, str]) -> float | None:
    value = report.get(path[0], {}).get(path[1])
    return float(value) if value is not None else None


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": mean(values),
        "std": pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _report_is_candidate(path: Path, report: dict[str, Any]) -> bool:
    """Return true for a role-detection run, excluding auxiliary reports."""
    experiment = report.get("experiment", {})
    required = ("architecture", "coinbase_mode", "graph_mode", "seed")
    return (
        all(key in experiment for key in required)
        and "test_reconstruction" in report
        and "assignments" in report
        and "roles" in report
        and path.name.startswith("report_")
    )


def _priority(path: Path) -> tuple[int, int]:
    """Prefer canonical final reports, then corrected reports, then legacy ones."""
    name = path.name
    if any(marker in name for marker in FINAL_MARKERS):
        return (3, int("corrected" in name))
    if "corrected" in name:
        return (2, 1)
    if "features_light" in name:
        return (1, 0)
    return (0, 0)


def _iter_reports(input_root: Path) -> Iterable[tuple[Path, dict[str, Any]]]:
    """Load one best report per (architecture, coinbase mode, seed)."""
    selected: dict[tuple[str, str, int], tuple[Path, dict[str, Any]]] = {}
    for path in sorted(input_root.glob("**/report_*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not _report_is_candidate(path, report):
            continue
        experiment = report["experiment"]
        key = (
            str(experiment["architecture"]),
            str(experiment["coinbase_mode"]),
            int(experiment["seed"]),
        )
        previous = selected.get(key)
        if previous is None or _priority(path) > _priority(previous[0]):
            selected[key] = (path, report)
    yield from sorted(selected.values(), key=lambda item: item[0].name)


def _cluster_sizes(report: dict[str, Any]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for cluster_id, data in report.get("roles", {}).items():
        size = data.get("size")
        if size is not None:
            sizes[str(cluster_id)] = int(size)
    return sizes


def _metadata(report: dict[str, Any]) -> dict[str, Any]:
    experiment = report.get("experiment", {})
    return {
        "graph_mode": experiment.get("graph_mode"),
        "architecture": experiment.get("architecture"),
        "coinbase_mode": experiment.get("coinbase_mode"),
        "feature_mode": experiment.get("node_feature_mode"),
        "clusters": experiment.get("clusters"),
        "limit": experiment.get("limit"),
        "num_nodes": experiment.get("num_nodes"),
        "num_edges": experiment.get("num_edges"),
        "coinbase_rows": experiment.get("coinbase_rows"),
        "feature_names": experiment.get("feature_names", []),
    }


def summarize(input_root: Path) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[tuple[int, Path, dict[str, Any]]]] = {}
    for path, report in _iter_reports(input_root):
        experiment = report["experiment"]
        key = (
            str(experiment.get("graph_mode")),
            str(experiment.get("architecture")),
            str(experiment.get("coinbase_mode")),
        )
        grouped.setdefault(key, []).append((int(experiment["seed"]), path, report))

    result: dict[str, Any] = {
        "feature_mode": "light",
        "source": str(input_root),
        "experiments": {},
    }
    for (graph_mode, architecture, coinbase_mode), runs in sorted(grouped.items()):
        metrics: dict[str, Any] = {}
        for name, path in METRICS:
            values = [
                value
                for _, _, report in runs
                if (value := _read_metric(report, path)) is not None
            ]
            if values:
                metrics[name] = _summary(values)
        cluster_ids = sorted({cluster for _, _, report in runs for cluster in _cluster_sizes(report)})
        cluster_sizes = {
            cluster: _summary(
                [_cluster_sizes(report)[cluster] for _, _, report in runs if cluster in _cluster_sizes(report)]
            )
            for cluster in cluster_ids
        }
        metadata = [_metadata(report) for _, _, report in runs]
        result["experiments"][f"{graph_mode}/{architecture}/{coinbase_mode}"] = {
            "graph_mode": graph_mode,
            "architecture": architecture,
            "coinbase_mode": coinbase_mode,
            "seeds": sorted(seed for seed, _, _ in runs),
            "reports": [str(path) for _, path, _ in runs],
            "metadata": metadata[0],
            "metadata_consistent": all(item == metadata[0] for item in metadata[1:]),
            "metrics": metrics,
            "cluster_sizes": cluster_sizes,
        }
    return result


def _write_csv(summary: dict[str, Any], output: Path) -> None:
    rows: list[dict[str, Any]] = []
    for key, experiment in summary["experiments"].items():
        row: dict[str, Any] = {
            "experiment": key,
            "graph_mode": experiment["graph_mode"],
            "architecture": experiment["architecture"],
            "coinbase_mode": experiment["coinbase_mode"],
            "seeds": ",".join(map(str, experiment["seeds"])),
        }
        for metric, values in experiment["metrics"].items():
            for statistic in ("mean", "std", "min", "max"):
                row[f"{metric}_{statistic}"] = values.get(statistic)
        rows.append(row)
    fieldnames = sorted({field for row in rows for field in row})
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    project_root = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "07_reports" / "unsupervised" / "role_detection" / "v1",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--csv-output", type=Path, default=None)
    args = parser.parse_args()

    summary = summarize(args.input_root)
    output = args.output or args.input_root / "summary_multiseed_light.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.csv_output:
        _write_csv(summary, args.csv_output)
        print(f"Tabella CSV salvata in: {args.csv_output}")
    print(f"Riepilogo salvato in: {output}")
    for key, values in summary["experiments"].items():
        test_auc = values["metrics"].get("test_roc_auc", {})
        silhouette = values["metrics"].get("silhouette", {})
        print(
            f"{key}: seed={values['seeds']} "
            f"silhouette={silhouette.get('mean', 0.0):.4f}±{silhouette.get('std', 0.0):.4f} "
            f"test_auc={test_auc.get('mean', 0.0):.4f}±{test_auc.get('std', 0.0):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

