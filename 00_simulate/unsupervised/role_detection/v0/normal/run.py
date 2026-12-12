"""Scoperta non supervisionata dei ruoli dei wallet con GCN + clustering."""

import sys
from pathlib import Path

UNSUPERVISED_ROOT = Path(__file__).resolve().parents[3]
if str(UNSUPERVISED_ROOT) not in sys.path:
    sys.path.insert(0, str(UNSUPERVISED_ROOT))

from kmeans import kmeans_assignments  # noqa: E402
from kmeans.analysis.cluster_analysis import (  # noqa: E402
    describe_clusters,
    interpret_clusters,
)
from .static_db import (  # noqa: E402
    NODE_NAMES,
    TRANSACTIONS,
)
from ..shared.graph_builder import build_graph_data  # noqa: E402
from role_detection.utils.gae_autoencoder.model_runner import train_and_encode_models  # noqa: E402
from role_detection.utils.gae_autoencoder.training import train_model  # noqa: E402


def _run_model(data, model_name: str, model_run) -> None:
    """Analizza gli embedding prodotti dal runner condiviso."""
    print(f"\n===== Role detection statica {model_name.upper()} =====")
    embeddings = model_run["embeddings"]

    assignments = kmeans_assignments(embeddings, n_clusters=4)
    describe_clusters(data, assignments)
    interpret_clusters(data, assignments)


def main() -> None:
    print("\n" + "=" * 72)
    print("ROLE DETECTION UNSUPERVISED - GCN + GAT SU GRAFO STATICO")
    print("=" * 72)
    print("Le etichette dei cluster sono descrittive, non ground truth supervisionato.")

    # Il grafo viene costruito una sola volta e riutilizzato dai due modelli.
    data = build_graph_data(TRANSACTIONS, node_names=NODE_NAMES, seed=42)

    # Training e inferenza sono condivisi con la modalità temporale.
    model_runs = train_and_encode_models(data, seed=42, train_fn=train_model)
    for model_name in ("gcn", "gat"):
        _run_model(data, model_name, model_runs[model_name])

    print("\nAssegnazioni dei wallet disponibili nell'output del programma.")
    print("\nNota:")
    print("  I ruoli sono euristici e descrittivi, non etichette supervisionate.")


if __name__ == "__main__":
    main()
