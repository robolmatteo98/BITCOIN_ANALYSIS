"""Esegue la role detection v1 usando feature aggregate dal database."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from argparse import Namespace

import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_assignments  # noqa: E402
from role_detection.utils.random_utils import set_seed  # noqa: E402
from role_detection.utils.gae_autoencoder.training import train_model  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from kmeans.print_graph import (  # noqa: E402
    plot_clustered_graph,
    plot_embedding_clusters,
)
from measure_algo import silhouette_score  # noqa: E402

from kmeans.analysis.cluster_analysis_v1 import assign_roles, describe_v1_clusters  # noqa: E402
from .data_from_db import (  # noqa: E402
    aggregate_wallet_graph_inputs,
    apply_coinbase_mode,
    load_v1_dataset,
    validate_v1_dataset,
)
from .graph_builder import build_graph_data  # noqa: E402
from .evaluation import (  # noqa: E402
    build_train_graph,
    evaluate_link_prediction,
    split_edges,
)
from .args import parse_args, select_node_features  # noqa: E402
from role_detection.report_paths import (  # noqa: E402
    normal_report_path,
    write_json,
)


def _build_output_paths(args: Namespace) -> tuple[Path, Path, Path]:
    """Costruisce i percorsi dei report e delle visualizzazioni della run."""
    # L'architettura viene sempre inclusa nel nome per evitare sovrascritture
    # quando si esegue una sola GNN alla volta.
    architecture_suffix = f"_{args.architecture}"
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    coinbase_suffix = f"_coinbase_{args.coinbase_mode}"
    output_suffix = f"{architecture_suffix}{coinbase_suffix}{tag_suffix}"

    report_filename = f"report{output_suffix}.json"
    report_path = normal_report_path(
        "v1",
        args.graph_mode,
        report_filename,
        execution_mode="normal",
        architecture=args.architecture,
        coinbase_mode=args.coinbase_mode,
    )

    if args.output is not None:
        output = args.output
        if output_suffix:
            output = output.with_name(
                f"{output.stem}{output_suffix}{output.suffix}"
            )
        report_path = output

    if args.graph_output is None:
        graph_path = normal_report_path(
            "v1",
            args.graph_mode,
            f"graph{output_suffix}.png",
            execution_mode="normal",
            architecture=args.architecture,
            coinbase_mode=args.coinbase_mode,
        )
    elif output_suffix:
        graph_path = args.graph_output.with_name(
            f"{args.graph_output.stem}{output_suffix}"
            f"{args.graph_output.suffix}"
        )
    else:
        graph_path = args.graph_output

    if args.cluster_output is None:
        cluster_path = normal_report_path(
            "v1",
            args.graph_mode,
            f"clusters{output_suffix}.png",
            execution_mode="normal",
            architecture=args.architecture,
            coinbase_mode=args.coinbase_mode,
        )
    elif output_suffix:
        cluster_path = args.cluster_output.with_name(
            f"{args.cluster_output.stem}{output_suffix}"
            f"{args.cluster_output.suffix}"
        )
    else:
        cluster_path = args.cluster_output

    return report_path, graph_path, cluster_path


def _run_pipeline(args: Namespace) -> int:
    report_path, args.graph_output, args.cluster_output = _build_output_paths(args)

    if args.limit < 1 or args.clusters < 1:
        raise ValueError("limit e clusters devono essere positivi")

    set_seed(args.seed)

    # Data Frames di flusso e feature. Il livello del grafo viene scelto dopo
    # il caricamento, così il database resta una sorgente unica.
    print("Caricamento transazioni e feature dal database...", flush=True)
    flows, address_features = load_v1_dataset(
        limit=args.limit,
        include_wallet_features=True,
    )
    raw_data_validation = validate_v1_dataset(flows, address_features)
    flows, address_features, coinbase_filter = apply_coinbase_mode(
        flows, address_features, args.coinbase_mode
    )
    # Il wallet mode aggrega le righe per coppia di wallet e quindi non
    # conserva una colonna transaction_id distinta per ogni transazione.
    # Conserviamo il conteggio esatto prima dell'aggregazione.
    transaction_count = int(flows["transaction_id"].dropna().astype(int).nunique())
    data_validation = validate_v1_dataset(flows, address_features)

    # Nel wallet mode cambiano sia gli archi sia le feature: il costruttore riceve già i DataFrame aggregati e crea un vero wallet -> wallet.
    if args.graph_mode == "wallet":
        flows, address_features = aggregate_wallet_graph_inputs(flows, address_features)

    # Il costruttore v1 crea la matrice P e le feature del livello richiesto.
    data = build_graph_data(
        flows,
        address_features,
        seed=args.seed,
        graph_mode=args.graph_mode,
        matrix_format=args.matrix_format,
    )

    # Il grafo e il clustering usano l'intero campione, mentre le tre
    # configurazioni selezionano soltanto le colonne fornite alla GNN.
    data.role_feature_names = list(data.feature_names)
    selected_features = select_node_features(data.feature_names, args.node_features)
    if args.coinbase_mode == "drop_all":
        # In questa variante le informazioni coinbase sono escluse anche
        # dalla matrice delle feature, non soltanto poste a zero nel dataset.
        selected_features = [
            name for name in selected_features
            if not name.startswith("coinbase_received_")
        ]
    selected_indices = [data.feature_names.index(name) for name in selected_features]
    data.X = data.X[:, selected_indices]
    data.feature_names = selected_features

    coinbase_count = int(data.coinbase_nodes.sum())
    regular_indices = torch.where(~data.coinbase_nodes)[0]
    if not len(regular_indices) and not coinbase_count:
        raise ValueError("il grafo non contiene nodi utilizzabili")
    if coinbase_count and args.clusters < 2 and len(regular_indices):
        raise ValueError(
            "con nodi coinbase e nodi normali servono almeno 2 cluster: "
            "uno coinbase-like e almeno uno K-Means"
        )
    regular_clusters = args.clusters - 1 if coinbase_count else args.clusters
    if regular_clusters > len(regular_indices):
        raise ValueError("i cluster K-Means superano il numero di nodi non coinbase")

    print(f"Transazioni richieste: {args.limit}")
    print(f"Transazioni usate per training e analisi: {transaction_count}")
    print(
        "Coinbase nel campione: "
        f"{data_validation['coinbase_transaction_count']} transazioni, "
        f"{data_validation['coinbase_flow_rows']} righe di flusso "
        f"({data_validation['coinbase_transaction_fraction']:.2%})"
    )
    print(
        "Nodi coinbase: "
        f"{data_validation['coinbase_address_count']} totali, "
        f"{data_validation['coinbase_only_address_count']} solo-coinbase, "
        f"{data_validation['coinbase_active_address_count']} con attività normale"
    )
    print(f"Modalità coinbase: {args.coinbase_mode}")
    if data_validation["all_zero_features"]:
        print(
            "Feature completamente nulle: "
            + ", ".join(data_validation["all_zero_features"])
        )
    if data_validation["constant_features"]:
        print(
            "Feature costanti: "
            + ", ".join(data_validation["constant_features"])
        )
    print(f"Flussi caricati: {len(flows)}")
    print(f"Righe coinbase nel campione: {int(flows['is_coinbase'].fillna(False).sum())}")
    print(f"Livello grafo: {args.graph_mode}")
    print(f"Nodi: {len(data.node_names)}")
    print(f"Nodi coinbase: {coinbase_count}")
    print(f"Feature per nodo: {len(data.feature_names)}")
    print(f"Archi positivi distinti: {data.positive_edges.shape[1]}")
    print(f"Matrice X: {tuple(data.X.shape)}")
    print(f"Matrice P: {tuple(data.P.shape)}")
    print(
        "Esempio nodo 0: "
        f"{data.node_names[0]} -> feature standardizzate "
        f"{data.X[0, :5].tolist()} ..."
    )
    print("\nFeature utilizzate:")
    print("  " + ", ".join(data.feature_names))
    print("\nAvvio training role detection v1...")

    # Gli archi vengono divisi prima del training. La matrice di propagazione
    # del modello contiene soltanto gli archi di training.
    train_data, test_data, edge_split = split_edges(
        data, seed=args.seed, test_ratio=args.test_ratio
    )
    train_data = build_train_graph(data, train_data)
    inference_data = replace(data, P=train_data.P)

    # Riutilizzo il GAE della baseline: cambia la rappresentazione dei nodi, non l'architettura di apprendimento, così il confronto resta controllato.
    model_run = train_and_encode_models(
        train_data,
        seed=args.seed,
        train_fn=train_model,
        extra_data=inference_data,
        architectures=(args.architecture,),
    )[args.architecture]
    model = model_run["model"]
    embeddings = model_run["extra_embeddings"]

    print(f"Embedding: {tuple(embeddings.shape)}")
    print("Esempio embedding nodo 0: " f"{embeddings[0, :5].tolist()} ...")

    train_metrics = evaluate_link_prediction(model, embeddings, train_data)
    test_metrics = evaluate_link_prediction(model, embeddings, test_data)
    print(
        "Ricostruzione train: "
        f"AUC={train_metrics['roc_auc']:.4f}, "
        f"AP={train_metrics['average_precision']:.4f}, "
        f"accuracy={train_metrics['accuracy']:.4f}"
    )
    print(
        "Ricostruzione test:  "
        f"AUC={test_metrics['roc_auc']:.4f}, "
        f"AP={test_metrics['average_precision']:.4f}, "
        f"accuracy={test_metrics['accuracy']:.4f}"
    )

    # I nodi coinbase hanno una semantica specifica e non vengono mescolati
    # ai ruoli appresi dal K-Means sugli archi address → address.
    assignments = torch.full((len(data.node_names),), -1, dtype=torch.long, device=embeddings.device)
    if len(regular_indices):
        regular_embeddings = embeddings[regular_indices]
        regular_assignments = kmeans_assignments(regular_embeddings, n_clusters=regular_clusters)
        assignments[regular_indices] = regular_assignments
        
    if args.plots:
        graph_output = plot_clustered_graph(
            data,
            assignments,
            args.graph_output,
            title="Role detection v1 - grafo clusterizzato",
            seed=args.seed,
        )
        print(f"Grafo clusterizzato salvato in: {graph_output}")
        cluster_output = plot_embedding_clusters(
            embeddings,
            assignments,
            args.cluster_output,
            title="Role detection v1 - cluster degli embedding",
        )
        print(f"Visualizzazione cluster salvata in: {cluster_output}")
    else:
        print("Visualizzazioni saltate (usa --plots per abilitarle).")
    silhouette = silhouette_score(embeddings, assignments)
    print(f"Silhouette score: {silhouette:.4f}")
    describe_v1_clusters(data, assignments)
    roles = assign_roles(data, assignments)

    print("\nRuoli assegnati:")
    for cluster_id in sorted(roles):
        result = roles[cluster_id]
        print(f"  Cluster {cluster_id}: {result['role']} ({result['size']} indirizzi)")
        print(f"    Wallet rappresentativo: {result['representative']}")

    report = {
        "experiment": {
            "database": "from_env",
            "mode": "normal",
            "limit": args.limit,
            "transaction_count": transaction_count,
            "seed": args.seed,
            "architecture": args.architecture,
            "matrix_format": args.matrix_format,
            "graph_mode": args.graph_mode,
            "node_feature_mode": args.node_features,
            "node_feature_names": data.feature_names,
            "clusters": args.clusters,
            "feature_names": data.feature_names,
            "num_nodes": len(data.node_names),
            "num_edges": int(data.positive_edges.shape[1]),
            "coinbase_rows": data_validation["coinbase_flow_rows"],
            "coinbase_transactions": data_validation["coinbase_transaction_count"],
            "coinbase_mode": args.coinbase_mode,
            "embedding_dim": int(embeddings.shape[1]),
            "silhouette_score": silhouette,
            "edge_split": edge_split,
        },
        "data_validation": data_validation,
        "data_validation_before_coinbase_filter": raw_data_validation,
        "coinbase_filter": coinbase_filter,
        "training_reconstruction": {
            **train_metrics,
            "positive_score_mean": float(
                model.score(embeddings, train_data.positive_edges).mean()
            ),
            "negative_score_mean": float(
                model.score(embeddings, train_data.negative_edges).mean()
            ),
        },
        "test_reconstruction": test_metrics,
        "nodes": data.node_names,
        "embeddings": embeddings.detach().cpu().tolist(),
        "assignments": assignments.detach().cpu().tolist(),
        "roles": {str(cluster_id): result for cluster_id, result in roles.items()},
    }
    write_json(report, report_path)
    print(f"\nReport salvato in: {report_path}")

    return 0


def main() -> int:
    args = parse_args()
    architectures = (
        ("gcn", "gat", "graphsage")
        if args.architecture == "both"
        else (args.architecture,)
    )
    graph_output = args.graph_output
    cluster_output = args.cluster_output
    for architecture in architectures:
        args.architecture = architecture
        args._all_architectures = len(architectures) > 1
        args.graph_output = graph_output
        args.cluster_output = cluster_output
        print(f"\n===== Role detection {architecture.upper()} =====", flush=True)
        _run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
