"""Esegue la role detection v1 separando fit ed evaluation window.

La pipeline condivide feature, gestione coinbase, costruzione del grafo,
selezione delle feature e valutazione con la v1 normale. La sola differenza
metodologica è che il modello viene addestrato sul fit window e applicato alla
evaluation window.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_fit, kmeans_predict  # noqa: E402
from kmeans.analysis.cluster_analysis_v1 import assign_roles, describe_v1_clusters  # noqa: E402
from kmeans.print_graph import plot_clustered_graph, plot_embedding_clusters  # noqa: E402
from measure_algo import silhouette_score  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from role_detection.utils.gae_autoencoder.training import train_model  # noqa: E402
from role_detection.utils.random_utils import set_seed  # noqa: E402
from role_detection.v1.shared.data_from_db.coinbase_filter import COINBASE_MODES, apply_coinbase_mode  # noqa: E402
from role_detection.v1.shared.data_from_db.validation import validate_v1_dataset  # noqa: E402
from role_detection.v1.shared.feature_config import NODE_FEATURE_MODES, select_node_features  # noqa: E402
from role_detection.v1.shared.graph_builder import build_graph_data  # noqa: E402
from role_detection.v1.shared.evaluation import evaluate_link_prediction  # noqa: E402

from .data_from_db import (  # noqa: E402
    aggregate_wallet_graph_inputs,
    load_scoped_features,
    load_v1_dataset,
    load_wallet_manifest,
    summarize_wallet_graph,
)
from .report_paths import (  # noqa: E402
    analysis_artifact_path,
    normalize_graph_mode,
    split_report_paths,
    write_split_json,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10000, help="dimensione della finestra temporale")
    parser.add_argument(
        "--fit-limit", "--history-limit", dest="fit_limit", type=int, default=8000,
        help="transazioni iniziali della finestra usate per il fit (alias legacy: --history-limit)",
    )
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--cluster-min", type=int, default=4)
    parser.add_argument("--cluster-max", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--graph-mode", choices=("address", "wallet"), default="address")
    parser.add_argument("--architecture", choices=("gcn", "gat", "graphsage", "both"), default="both")
    parser.add_argument("--matrix-format", choices=("dense", "sparse"), default="sparse")
    parser.add_argument("--node-features", choices=NODE_FEATURE_MODES, default="rich")
    parser.add_argument("--coinbase-mode", choices=COINBASE_MODES, default="keep")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--graph-output", type=Path, default=None)
    parser.add_argument("--cluster-output", type=Path, default=None)
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args(argv)


def _select_encoder_features(data: Any, mode: str, coinbase_mode: str) -> Any:
    """Applica la stessa selezione di feature della pipeline normale."""
    data.role_feature_names = list(data.feature_names)
    selected = select_node_features(data.feature_names, mode)
    if coinbase_mode == "drop_all":
        selected = [name for name in selected if not name.startswith("coinbase_received_")]
    indices = [data.feature_names.index(name) for name in selected]
    data.X = data.X[:, indices]
    data.feature_names = selected
    return data


def _prepare_graph(
    flows: Any,
    features: Any,
    args: argparse.Namespace,
    split: str,
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    raw_validation = validate_v1_dataset(flows, features)
    flows, features, coinbase_filter = apply_coinbase_mode(
        flows, features, args.coinbase_mode
    )
    wallet_diagnostics = None
    if args.graph_mode == "wallet":
        flows, features = aggregate_wallet_graph_inputs(flows, features, split=split)
        wallet_diagnostics = summarize_wallet_graph(flows, features)
    data = build_graph_data(
        flows,
        features,
        seed=args.seed,
        graph_mode=args.graph_mode,
        matrix_format=args.matrix_format,
    )
    data = _select_encoder_features(data, args.node_features, args.coinbase_mode)
    return data, raw_validation, coinbase_filter, wallet_diagnostics


def _temporal_assignments(
    data: Any,
    embeddings: torch.Tensor,
    centroids: torch.Tensor,
) -> torch.Tensor:
    """Assegna i nodi della finestra ai centroidi appresi sullo storico."""
    regular_indices = torch.where(~data.coinbase_nodes)[0]
    assignments = torch.full(
        (len(data.node_names),), -1, dtype=torch.long, device=embeddings.device
    )
    if len(regular_indices):
        assignments[regular_indices] = kmeans_predict(
            embeddings[regular_indices], centroids
        )
    return assignments


def _load_fit_evaluation(args: argparse.Namespace):
    database = None
    manifest = None
    try:
        manifest = load_wallet_manifest()
    except FileNotFoundError:
        # Senza un manifest si mantiene la selezione SQL predefinita. Quando
        # il manifest esiste, invece, la finestra è identica per address e
        # wallet: cambia soltanto la granularità del grafo.
        manifest = None

    if manifest is not None:
        manifest_fit_limit = manifest.get(
            "requested_fit_limit", manifest.get("fit_limit", manifest.get("history_limit"))
        )
        manifest_regular_limit = manifest.get("requested_regular_limit", manifest["limit"])
        expected = (int(manifest_regular_limit), int(manifest_fit_limit))
        if expected != (args.limit, args.fit_limit):
            raise ValueError(
                "il manifest wallet non corrisponde a --limit/--fit-limit: "
                f"manifest={expected[0]}/{expected[1]}, "
                f"richiesto={args.limit}/{args.fit_limit}"
            )
        transaction_ids = [int(value) for value in manifest["transaction_ids"]]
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
        transaction_ids = None
        fit_ids = None
        evaluation_ids = None

    all_flows, _ = load_v1_dataset(
        database,
        len(transaction_ids) if transaction_ids is not None else args.limit,
        fit_limit=args.fit_limit,
        include_features=False,
        transaction_ids=transaction_ids,
    )
    if fit_ids is None:
        transaction_ids = sorted(all_flows["transaction_id"].dropna().astype(int).unique().tolist())
        fit_ids = transaction_ids[:args.fit_limit]
        evaluation_ids = transaction_ids[args.fit_limit:args.limit]
    if not fit_ids or not evaluation_ids:
        raise ValueError("servono sia transazioni per il fit sia per la valutazione")

    fit_flows = all_flows[all_flows["transaction_id"].isin(fit_ids)].copy()
    evaluation_flows = all_flows[all_flows["transaction_id"].isin(evaluation_ids)].copy()
    fit_features = load_scoped_features(
        database, fit_ids, flows=fit_flows, split="history", include_wallet_features=True
    )
    evaluation_features = load_scoped_features(
        database, evaluation_ids, flows=evaluation_flows, split="analysis", include_wallet_features=True
    )
    return fit_ids, evaluation_ids, fit_flows, evaluation_flows, fit_features, evaluation_features


def _run_pipeline(args: argparse.Namespace, architecture: str) -> int:
    set_seed(args.seed)
    args.graph_mode = normalize_graph_mode(args.graph_mode)
    if args.limit < 1 or args.fit_limit < 1 or args.fit_limit >= args.limit:
        raise ValueError("limit e fit-limit devono essere positivi e fit-limit deve essere minore di limit")
    if args.clusters < 1 or args.cluster_min < 1 or args.cluster_max < args.cluster_min:
        raise ValueError("clusters e intervallo di scansione devono essere positivi")

    print("Caricamento storico e finestra di analisi dal database...", flush=True)
    (
        fit_ids, evaluation_ids, fit_flows, evaluation_flows,
        fit_features, evaluation_features,
    ) = _load_fit_evaluation(args)

    fit_data, fit_validation, fit_filter, fit_wallet = _prepare_graph(
        fit_flows, fit_features, args, "history"
    )
    evaluation_data, evaluation_validation, evaluation_filter, evaluation_wallet = _prepare_graph(
        evaluation_flows, evaluation_features, args, "analysis"
    )
    if fit_data.feature_names != evaluation_data.feature_names:
        raise ValueError("fit window e evaluation window hanno feature diverse dopo la selezione")

    print(f"Transazioni fit window: {len(fit_ids)}")
    print(f"Transazioni evaluation window: {len(evaluation_ids)}")
    print(f"Architettura: {architecture.upper()}")
    print(f"Feature utilizzate: {', '.join(fit_data.feature_names)}")
    print("Training esclusivamente sullo storico...", flush=True)

    model_run = train_and_encode_models(
        fit_data,
        seed=args.seed,
        train_fn=train_model,
        extra_data=evaluation_data,
        architectures=(architecture,),
    )[architecture]
    model = model_run["model"]
    fit_embeddings = model_run["embeddings"]
    evaluation_embeddings = model_run["extra_embeddings"]

    fit_metrics = evaluate_link_prediction(model, fit_embeddings, fit_data)
    evaluation_metrics = evaluate_link_prediction(model, evaluation_embeddings, evaluation_data)
    fit_regular = torch.where(~fit_data.coinbase_nodes)[0]
    evaluation_regular = torch.where(~evaluation_data.coinbase_nodes)[0]
    candidate_clusters = [args.clusters] if args.clusters else list(range(args.cluster_min, args.cluster_max + 1))
    sweep_results = []
    candidates = {}
    for cluster_count in candidate_clusters:
        regular_clusters = cluster_count - 1 if int(evaluation_data.coinbase_nodes.sum()) else cluster_count
        if regular_clusters < 1 or regular_clusters > len(fit_regular):
            raise ValueError("i cluster richiesti superano i nodi storici utilizzabili")
        _, centroids = kmeans_fit(fit_embeddings[fit_regular], n_clusters=regular_clusters)
        assignments = _temporal_assignments(evaluation_data, evaluation_embeddings, centroids)
        score = silhouette_score(
            evaluation_embeddings[evaluation_regular], assignments[evaluation_regular]
        ) if len(evaluation_regular) else float("nan")
        roles = assign_roles(evaluation_data, assignments)
        candidates[cluster_count] = (assignments, roles)
        sweep_results.append({
            "clusters": cluster_count,
            "silhouette_score": float(score),
            "cluster_sizes": {
                str(cluster): int((assignments == cluster).sum())
                for cluster in sorted(set(assignments.tolist()))
            },
            "roles": {str(cluster): value["role"] for cluster, value in roles.items()},
        })

    best = max(
        sweep_results,
        key=lambda item: item["silhouette_score"]
        if item["silhouette_score"] == item["silhouette_score"] else float("-inf"),
    )
    assignments, roles = candidates[best["clusters"]]
    silhouette = best["silhouette_score"]

    tag = f"_{args.run_tag}" if args.run_tag else ""
    suffix = f"_{architecture}_coinbase_{args.coinbase_mode}{tag}"
    report_paths = split_report_paths(
        "v1",
        args.graph_mode,
        f"temporal{suffix}.json",
        execution_mode="temporal",
        architecture=architecture,
        coinbase_mode=args.coinbase_mode,
    )
    if args.output is not None:
        evaluation_path = args.output.with_name(
            f"{args.output.stem}{suffix}{args.output.suffix}"
        )
        report_paths = {
            "fit_window": evaluation_path,
            "evaluation_window": evaluation_path,
            "analysis": evaluation_path,
        }
    graph_output = args.graph_output or analysis_artifact_path(
        "v1",
        args.graph_mode,
        f"temporal_graph{suffix}.png",
        execution_mode="temporal",
        architecture=architecture,
        coinbase_mode=args.coinbase_mode,
    )
    cluster_output = args.cluster_output or analysis_artifact_path(
        "v1",
        args.graph_mode,
        f"temporal_clusters{suffix}.png",
        execution_mode="temporal",
        architecture=architecture,
        coinbase_mode=args.coinbase_mode,
    )
    if args.plots:
        plot_clustered_graph(evaluation_data, assignments, graph_output, title="Role detection v1 temporale", seed=args.seed)
        plot_embedding_clusters(
            evaluation_embeddings,
            assignments,
            cluster_output,
            title="Role detection v1 temporale - embedding",
        )

    report = {
        "experiment": {
            "database": "from_env",
            "mode": "temporal",
            "fit_transaction_ids": fit_ids,
            "evaluation_transaction_ids": evaluation_ids,
            "fit_limit": args.fit_limit,
            "evaluation_limit": len(evaluation_ids),
            "seed": args.seed,
            "architecture": architecture,
            "matrix_format": args.matrix_format,
            "graph_mode": args.graph_mode,
            "node_feature_mode": args.node_features,
            "node_feature_names": fit_data.feature_names,
            "coinbase_mode": args.coinbase_mode,
            "clusters": best["clusters"],
            "cluster_sweep": sweep_results,
            "fit_num_nodes": len(fit_data.node_names),
            "evaluation_num_nodes": len(evaluation_data.node_names),
            "evaluation_num_edges": int(evaluation_data.positive_edges.shape[1]),
            "evaluation_coinbase_nodes": int(evaluation_data.coinbase_nodes.sum()),
            "embedding_dim": int(evaluation_embeddings.shape[1]),
            "silhouette_score": float(silhouette),
        },
        "fit_validation": fit_validation,
        "evaluation_validation": evaluation_validation,
        "fit_coinbase_filter": fit_filter,
        "evaluation_coinbase_filter": evaluation_filter,
        "fit_wallet_graph": fit_wallet,
        "evaluation_wallet_graph": evaluation_wallet,
        "fit_reconstruction": fit_metrics,
        "evaluation_reconstruction": evaluation_metrics,
        "evaluation_nodes": evaluation_data.node_names,
        "evaluation_embeddings": evaluation_embeddings.detach().cpu().tolist(),
        "assignments": assignments.detach().cpu().tolist(),
        "roles": {str(cluster): value for cluster, value in roles.items()},
    }
    write_split_json(report, report_paths)
    print(f"Report temporal salvato per {architecture.upper()}: {report_paths}")
    return 0


def main() -> int:
    args = parse_args()
    architectures = ("gcn", "gat", "graphsage") if args.architecture == "both" else (args.architecture,)
    for architecture in architectures:
        print(f"\n===== Role detection temporale {architecture.upper()} =====", flush=True)
        _run_pipeline(args, architecture)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
