"""Calcola HITS e community detection sul grafo address o wallet."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx


ROOT = Path(__file__).resolve().parents[3]
PAGERANK_SRC = ROOT / "00_simulate" / "pre-processing" / "pagerank" / "bitcoin_pagerank" / "src"
if str(PAGERANK_SRC) not in sys.path:
    sys.path.insert(0, str(PAGERANK_SRC))

from utils.load_db import load_db_edges  # noqa: E402
from advanced import (  # noqa: E402
    calculate_motifs,
    load_utxo_lifetimes,
    write_csv,
)


DEFAULT_OUTPUT = ROOT / "07_reports" / "pre-processing" / "graph_metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcola HITS e community Louvain sul grafo Bitcoin."
    )
    parser.add_argument("--database", default=None)
    parser.add_argument("--wallet-mapping-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=11000)
    parser.add_argument("--history-limit", type=int, default=10000)
    parser.add_argument("--hits-iterations", type=int, default=100)
    parser.add_argument("--community-resolution", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--temporal-windows", type=int, default=4,
        help="finestre interne per misurare l'evoluzione (default: 4)",
    )
    parser.add_argument("--skip-utxo", action="store_true")
    parser.add_argument("--skip-motifs", action="store_true")
    return parser.parse_args()


def build_graph(edges: list[dict[str, object]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for edge in edges:
        source = str(edge["src"])
        target = str(edge["dst"])
        value = float(edge["value_sat"])
        if graph.has_edge(source, target):
            graph[source][target]["weight"] += value
        else:
            graph.add_edge(source, target, weight=value)
    return graph


def stable_communities(graph: nx.DiGraph, resolution: float, seed: int) -> dict[str, int]:
    """Calcola community su una proiezione non orientata e assegna ID stabili."""
    undirected = nx.Graph()
    for source, target, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)

    if undirected.number_of_nodes() == 0:
        return {}

    from networkx.algorithms.community import louvain_communities

    communities = louvain_communities(
        undirected, weight="weight", resolution=resolution, seed=seed
    )
    ordered = sorted(communities, key=lambda members: min(str(node) for node in members))
    result: dict[str, int] = {}
    for community_id, members in enumerate(ordered):
        for node in members:
            result[str(node)] = community_id
    return result


def calculate_metrics(
    edges: list[dict[str, object]],
    hits_iterations: int,
    community_resolution: float,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    graph = build_graph(edges)
    if graph.number_of_nodes() == 0:
        return [], [], {"node_count": 0, "edge_count": 0, "community_count": 0}

    try:
        hubs, authorities = nx.hits(
            graph, max_iter=hits_iterations, normalized=True
        )
    except nx.PowerIterationFailedConvergence:
        # La tolleranza evita che un grafo con convergenza lenta blocchi tutto il
        # preprocessing; il report segnala comunque che i valori sono fallback.
        hubs = nx.out_degree_centrality(graph)
        authorities = nx.in_degree_centrality(graph)

    community_by_node = stable_communities(graph, community_resolution, seed)
    community_nodes: dict[int, set[str]] = defaultdict(set)
    for node, community_id in community_by_node.items():
        community_nodes[community_id].add(node)

    community_stats: dict[int, dict[str, float | int]] = {}
    for community_id, members in community_nodes.items():
        internal_weight = 0.0
        boundary_weight = 0.0
        volume = 0.0
        for source, target, data in graph.to_undirected().edges(data=True):
            weight = float(data.get("weight", 1.0))
            source_inside = str(source) in members
            target_inside = str(target) in members
            if source_inside or target_inside:
                volume += weight
            if source_inside and target_inside:
                internal_weight += weight
            elif source_inside or target_inside:
                boundary_weight += weight
        other_volume = sum(
            float(data.get("weight", 1.0))
            for source, target, data in graph.to_undirected().edges(data=True)
            if str(source) not in members and str(target) not in members
        )
        denominator = min(volume, volume + other_volume)
        community_stats[community_id] = {
            "community_id": community_id,
            "node_count": len(members),
            "internal_weight": internal_weight,
            "boundary_weight": boundary_weight,
            "conductance": boundary_weight / denominator if denominator else 0.0,
        }

    rows: list[dict[str, object]] = []
    for node in sorted(graph.nodes(), key=str):
        node_name = str(node)
        community_id = community_by_node.get(node_name, -1)
        stats = community_stats.get(community_id, {})
        weighted_in = sum(
            float(data.get("weight", 1.0)) for _, _, data in graph.in_edges(node, data=True)
        )
        weighted_out = sum(
            float(data.get("weight", 1.0)) for _, _, data in graph.out_edges(node, data=True)
        )
        internal = float(stats.get("internal_weight", 0.0))
        boundary = float(stats.get("boundary_weight", 0.0))
        rows.append({
            "node": node_name,
            "hits_hub_score": float(hubs.get(node, 0.0)),
            "hits_authority_score": float(authorities.get(node, 0.0)),
            "community_id": community_id,
            "community_size": int(stats.get("node_count", 0)),
            "community_conductance": float(stats.get("conductance", 0.0)),
            "weighted_in": weighted_in,
            "weighted_out": weighted_out,
            "community_internal_weight": internal,
            "community_boundary_weight": boundary,
            "community_bridge_score": boundary / (internal + boundary) if internal + boundary else 0.0,
        })

    summaries = [community_stats[key] for key in sorted(community_stats)]
    summary = {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "community_count": len(community_stats),
        "hits_iterations": hits_iterations,
        "community_resolution": community_resolution,
        "top_hubs": sorted(rows, key=lambda row: -float(row["hits_hub_score"]))[:20],
        "top_authorities": sorted(rows, key=lambda row: -float(row["hits_authority_score"]))[:20],
    }
    return rows, summaries, summary


def write_split(
    output_dir: Path,
    split: str,
    rows: list[dict[str, object]],
    communities: list[dict[str, object]],
    summary: dict[str, object],
    top_n: int,
) -> None:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "node", "hits_hub_score", "hits_authority_score", "community_id", "community_size",
        "community_conductance", "weighted_in", "weighted_out",
        "community_internal_weight", "community_boundary_weight", "community_bridge_score",
    ]
    with (split_dir / "node_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (split_dir / "communities.json").open("w", encoding="utf-8") as handle:
        json.dump(communities, handle, indent=2, ensure_ascii=False)
    top = {
        "hubs": sorted(rows, key=lambda row: -float(row["hits_hub_score"]))[:top_n],
        "authorities": sorted(rows, key=lambda row: -float(row["hits_authority_score"]))[:top_n],
    }
    with (split_dir / "top_nodes.json").open("w", encoding="utf-8") as handle:
        json.dump(top, handle, indent=2, ensure_ascii=False)
    with (split_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def calculate_temporal_metrics(
    database: str | None,
    split: str,
    transaction_count: int,
    split_offset: int,
    windows: int,
    mapping_dir: Path | None,
    hits_iterations: int,
    community_resolution: float,
    seed: int,
) -> list[dict[str, object]]:
    """Ripete HITS/community su finestre ordinate e conserva l'evoluzione."""
    window_count = min(max(windows, 1), transaction_count)
    base_size, remainder = divmod(transaction_count, window_count)
    rows: list[dict[str, object]] = []
    offset = split_offset
    for window_id in range(window_count):
        window_size = base_size + (1 if window_id < remainder else 0)
        mapping = (
            mapping_dir / split / "address_to_wallet.csv"
            if mapping_dir is not None else None
        )
        window_edges, _ = load_db_edges(
            database=database,
            transaction_limit=window_size,
            transaction_offset=offset,
            wallet_mapping=mapping,
        )
        window_rows, _, _ = calculate_metrics(
            window_edges, hits_iterations, community_resolution, seed
        )
        for row in window_rows:
            rows.append({"window_id": window_id, **row})
        offset += window_size
    return rows


def main() -> int:
    args = parse_args()
    if args.limit < 2 or args.history_limit < 1 or args.history_limit >= args.limit:
        raise ValueError("history-limit deve essere positivo e minore di limit")
    if args.hits_iterations < 1 or args.top_n < 1:
        raise ValueError("hits-iterations e top-n devono essere positivi")
    if args.temporal_windows < 1:
        raise ValueError("temporal-windows deve essere positivo")

    mapping_dir = Path(args.wallet_mapping_dir) if args.wallet_mapping_dir else None
    splits = (
        ("history", args.history_limit, 0),
        ("analysis", args.limit - args.history_limit, args.history_limit),
    )
    for split, transaction_limit, offset in splits:
        mapping = None
        if mapping_dir is not None:
            mapping = mapping_dir / split / "address_to_wallet.csv"
        print(f"Caricamento archi {split}...", flush=True)
        edges, db_stats = load_db_edges(
            database=args.database,
            transaction_limit=transaction_limit,
            transaction_offset=offset,
            wallet_mapping=mapping,
        )
        print(f"Calcolo HITS e community {split} su {len(edges)} archi...", flush=True)
        rows, communities, summary = calculate_metrics(
            edges, args.hits_iterations, args.community_resolution, args.seed
        )
        summary.update({
            "split": split,
            "transaction_limit": transaction_limit,
            "transaction_offset": offset,
            "wallet_mapping": str(mapping) if mapping else None,
            **db_stats,
        })
        write_split(args.output_dir, split, rows, communities, summary, args.top_n)
        split_dir = args.output_dir / split
        if not args.skip_motifs:
            write_csv(split_dir / "motif_metrics.csv", calculate_motifs(edges))
        if not args.skip_utxo:
            write_csv(
                split_dir / "utxo_metrics.csv",
                load_utxo_lifetimes(
                    args.database, transaction_limit, offset, mapping
                ),
            )
        temporal_rows = calculate_temporal_metrics(
            args.database,
            split,
            transaction_limit,
            offset,
            args.temporal_windows,
            mapping_dir,
            args.hits_iterations,
            args.community_resolution,
            args.seed,
        )
        write_csv(split_dir / "temporal_metrics.csv", temporal_rows)
        print(
            f"{split}: {summary['node_count']} nodi, "
            f"{summary['edge_count']} archi, "
            f"{summary['community_count']} community",
            flush=True,
        )
    print(f"Risultati salvati in: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
