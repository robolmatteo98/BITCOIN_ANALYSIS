"""Genera figure sintetiche per il run wallet-to-wallet conservative."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


ROOT = Path("07_reports/unsupervised/wallet_to_wallet/wide_conservative")
GRAPH = ROOT / "temporal/train_graph"
BENCHMARK = ROOT / "temporal/benchmark"
DIAGNOSTICS = ROOT / "wallet_diagnostics"
FIGURES = ROOT / "figures"


def load_graph() -> tuple[nx.DiGraph, dict[str, int]]:
    edges = pd.read_csv(GRAPH / "edges.csv")
    assignments = pd.read_csv(
        BENCHMARK / "seed_42/gnn_role_aware_graphsage_structural_train_assignments.csv"
    )
    labels = dict(zip(assignments["address"].astype(str), assignments["cluster"].astype(int)))
    graph = nx.DiGraph()
    graph.add_nodes_from(labels)
    graph.add_edges_from(
        (str(row.from_address), str(row.to_address), {
            "weight": float(row.total_amount),
            "flow_count": int(row.flow_count),
        })
        for row in edges.itertuples(index=False)
        if str(row.from_address) != str(row.to_address)
    )
    return graph, labels


def plot_network() -> None:
    graph, labels = load_graph()
    layout = nx.spring_layout(graph, seed=42, k=0.65, iterations=150, weight=None)
    degree = dict(graph.degree())
    sizes = [35 + 22 * degree.get(node, 0) for node in graph.nodes]
    colors = [labels.get(node, -1) for node in graph.nodes]
    widths = [0.35 + min(2.2, 0.25 * graph.edges[node, target]["flow_count"])
              for node, target in graph.edges]

    fig, axis = plt.subplots(figsize=(11, 8), dpi=180)
    nx.draw_networkx_edges(
        graph, layout, ax=axis, arrows=True, arrowsize=5, width=widths,
        alpha=0.28, edge_color="#64748b", connectionstyle="arc3,rad=0.04",
    )
    nodes = nx.draw_networkx_nodes(
        graph, layout, ax=axis, node_size=sizes, node_color=colors,
        cmap="tab10", linewidths=0.5, edgecolors="#0f172a", alpha=0.92,
    )
    nodes.set_clim(-0.5, 7.5)
    axis.set_title("Wallet-to-wallet graph · conservative clustering\n"
                   "Node color: GraphSAGE role-aware cluster · size: degree")
    axis.text(
        0.01, 0.01,
        f"{graph.number_of_nodes()} wallet nel train · {graph.number_of_edges()} archi non-self-loop",
        transform=axis.transAxes, fontsize=9, color="#475569",
    )
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "wallet_to_wallet_graph.png", bbox_inches="tight")
    plt.close(fig)


def plot_benchmark() -> None:
    summary = pd.read_csv(BENCHMARK / "temporal_benchmark_summary.csv")
    gnn = summary[summary["model"].isin(["gnn_standard", "gnn_role_aware"])].copy()
    means = gnn.groupby(["architecture", "model"])["train_silhouette"].agg(["mean", "std"]).reset_index()
    diagnostics = json.loads((DIAGNOSTICS / "wallet_diagnostics_summary.json").read_text())
    curve = diagnostics["supercluster_curve"]
    thresholds = [10, 50, 100]
    shares = [100 * curve[str(value)]["address_share"] for value in thresholds]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    for model, color, label in [
        ("gnn_standard", "#64748b", "GNN standard"),
        ("gnn_role_aware", "#2563eb", "GNN role-aware"),
    ]:
        values = means[means["model"] == model]
        right.errorbar(
            values["architecture"], values["mean"], yerr=values["std"].fillna(0),
            marker="o", linewidth=2, capsize=4, color=color, label=label,
        )
    right.set_ylim(0, 1)
    right.set_ylabel("Silhouette media sui 4 seed")
    right.set_title("Qualità della separazione degli embedding")
    right.grid(axis="y", alpha=0.25)
    right.legend(frameon=False)

    left.plot(thresholds, shares, marker="o", linewidth=2.5, color="#d97706")
    for threshold, share in zip(thresholds, shares):
        left.annotate(f"{share:.1f}%", (threshold, share), textcoords="offset points", xytext=(0, 8), ha="center")
    left.set_xticks(thresholds)
    left.set_xlabel("Dimensione minima del super-cluster (indirizzi)")
    left.set_ylabel("Quota di indirizzi coperta (%)")
    left.set_title("Massa nei super-cluster")
    left.set_ylim(0, 100)
    left.grid(axis="y", alpha=0.25)

    fig.suptitle("Risultati wallet-to-wallet · finestra conservative", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES / "wallet_to_wallet_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_network()
    plot_benchmark()
    print(f"Figure scritte in {FIGURES}")


if __name__ == "__main__":
    main()
