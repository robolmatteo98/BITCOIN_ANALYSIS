"""Orchestratore della role detection temporale base.

Il modello viene addestrato esclusivamente sullo storico; gli indirizzi della
finestra successiva vengono poi assegnati ai centroidi appresi sullo storico.
"""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
UNSUPERVISED_ROOT = PACKAGE_ROOT.parent.parent.parent
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_fit, kmeans_predict  # noqa: E402
from kmeans.analysis.cluster_analysis import (  # noqa: E402
    describe_clusters,
    interpret_clusters,
)
from kmeans.print_graph import (  # noqa: E402
    plot_clustered_graph,
    plot_embedding_clusters,
)
from measure_algo import silhouette_score  # noqa: E402
from .data_from_db_temporal import load_transactions  # noqa: E402
from .args_temporal import parse_args  # noqa: E402
from .prepare_data_temporal import prepare_periods  # noqa: E402
from .report_temporal import build_report, save_report  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from role_detection.utils.gae_autoencoder.training import train_model  # noqa: E402
from role_detection.utils.random_utils import set_seed  # noqa: E402


def _run_model(
    args,
    model_name: str,
    model_run,
    history_data,
    analysis_data,
    history_ids,
    analysis_ids,
) -> None:

    args.model_name = model_name
    output_suffix = f"_{model_name}"
    output = args.output.with_name(f"{args.output.stem}{output_suffix}{args.output.suffix}")
    graph_output = args.graph_output.with_name(f"{args.graph_output.stem}{output_suffix}{args.graph_output.suffix}")
    cluster_output = args.cluster_output.with_name(f"{args.cluster_output.stem}{output_suffix}{args.cluster_output.suffix}")

    # Gli embedding sono prodotti dal runner condiviso usando pesi appresi
    # esclusivamente sullo storico.
    history_embeddings = model_run["embeddings"]
    analysis_embeddings = model_run["extra_embeddings"]

    # I centroidi vengono appresi sullo storico; gli embedding della finestra
    # vengono poi assegnati ai centroidi già appresi.
    _, centroids = kmeans_fit(history_embeddings, n_clusters=args.clusters)
    assignments = kmeans_predict(analysis_embeddings, centroids)

    # Produco le visualizzazioni della finestra futura, colorata secondo i
    # cluster determinati dal modello.
    graph_output = plot_clustered_graph(
        analysis_data, assignments, graph_output,
        title=f"Role detection temporale {model_name.upper()} - grafo clusterizzato",
        seed=args.seed,
    )
    cluster_output = plot_embedding_clusters(
        analysis_embeddings, assignments, cluster_output,
        title=f"Role detection temporale {model_name.upper()} - cluster degli embedding",
    )

    # Misuro la separazione dei cluster nella finestra di analisi.
    silhouette = silhouette_score(analysis_embeddings, assignments)
    print(f"Grafo clusterizzato salvato in: {graph_output}")
    print(f"Visualizzazione cluster salvata in: {cluster_output}")
    print(f"Silhouette score finestra: {silhouette:.4f}")
    describe_clusters(analysis_data, assignments)
    roles = interpret_clusters(analysis_data, assignments)

    # Salvo embedding, centroidi, assegnazioni e ruoli in un report JSON.
    report = build_report(
        args, history_ids, analysis_ids, history_data, analysis_data,
        history_embeddings, analysis_embeddings, centroids, assignments,
        roles, silhouette,
    )
    save_report(report, output)
    print(f"Report salvato in: {output}")


def main() -> int:
    args = parse_args()

    # Controlli di base sugli argomenti della pipeline temporale.
    if args.limit < 1 or args.history_limit < 1 or args.clusters < 1:
        raise ValueError("limit, history-limit e clusters devono essere positivi")

    # Imposto il seed e carico una sola volta storico e finestra di analisi.
    set_seed(args.seed)

    print("Caricamento storico e finestra di analisi dal database...", flush=True)
    rows = load_transactions(limit=args.history_limit + args.limit)
    if rows.empty:
        raise ValueError("il database non contiene flussi address -> address")

    # Costruisco due grafi separati: il grafo storico per il training e il
    # grafo della finestra successiva per l'assegnazione dei nodi.
    history_data, analysis_data, history_ids, analysis_ids = prepare_periods(
        rows, entity=args.entity, history_limit=args.history_limit, seed=args.seed
    )
    print(f"Transazioni storiche: {len(history_ids)}")
    print(f"Transazioni nella finestra: {len(analysis_ids)}")
    print(f"Nodi storici: {len(history_data.node_names)}")
    print(f"Nodi nella finestra: {len(analysis_data.node_names)}")
    print(f"Entità analizzata: {args.entity}")
    print("Training esclusivamente sullo storico...")

    # Training e inferenza di GCN e GAT sono eseguiti una sola volta ciascuno.
    model_runs = train_and_encode_models(
        history_data, seed=args.seed, train_fn=train_model, extra_data=analysis_data
    )

    for model_name in ("gcn", "gat"):
        print(f"\n===== Role detection temporale {model_name.upper()} =====")
        _run_model(
            args, model_name, model_runs[model_name], history_data, analysis_data,
            history_ids, analysis_ids,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
