"""Costruisce il grafo address-address e feature strutturali dalla finestra."""

from __future__ import annotations

import json

import networkx as nx
import pandas as pd

from cli import parse_args
from edges import aggregate_edges
from features import build_node_features
from metrics import build_graph, calculate_graph_metrics
from preprocessing import prepare_flows


def main() -> None:
    args = parse_args()
    flows = prepare_flows(args.input_dir, args.flows_file)
    grouped = aggregate_edges(flows)
    graph = build_graph(flows, grouped)
    metrics = calculate_graph_metrics(
        graph,
        args.betweenness_k,
        advanced_topology=args.advanced_topology,
    )
    features = build_node_features(flows, grouped, metrics)

    behavior_columns = []
    if args.behavior_features_file is not None:
        behavior = pd.read_csv(args.behavior_features_file)
        behavior["address"] = behavior["address"].astype(str)
        behavior_columns = [
            column
            for column in behavior.columns
            if column != "address" and column not in features.columns
        ]
        features = features.merge(
            behavior[["address", *behavior_columns]],
            on="address",
            how="left",
        )
        features[behavior_columns] = features[behavior_columns].fillna(0.0)

        # Gli aggregati base arrivano dal grafo. La coinbase viene aggiunta
        # solo qui, senza ricalcolare flussi e volumi nel modulo di enrichment.
        coinbase_volume = features.get("behavior_coinbase_in_volume", 0.0)
        received_volume = features["in_volume"] + coinbase_volume
        features["behavior_volume_total"] = (
            features["out_volume"] + received_volume
        )
        features["behavior_volume_net"] = (
            features["out_volume"] - received_volume
        )
        features["behavior_in_out_ratio"] = (
            received_volume / features["out_volume"].replace(0.0, float("nan"))
        ).replace([float("inf"), float("-inf")], float("nan")).fillna(0.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output_dir / "node_features.csv", index=False)
    grouped.to_csv(args.output_dir / "edges.csv", index=False)
    manifest = {
        "nodes": graph.number_of_nodes(),
        "directed_edges": graph.number_of_edges(),
        "topology_edges": metrics["topology_graph"].number_of_edges(),
        "self_loop_edges": nx.number_of_selfloops(graph),
        "aggregated_edges": len(grouped),
        "weak_components": nx.number_weakly_connected_components(metrics["topology_graph"]),
        "behavior_features_file": str(args.behavior_features_file) if args.behavior_features_file else None,
        "behavior_feature_count": len(behavior_columns),
        "advanced_topology": args.advanced_topology,
        "betweenness_k": args.betweenness_k,
    }
    (args.output_dir / "graph_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "topology_edges": metrics["topology_graph"].number_of_edges(),
        "aggregated_edges": len(grouped),
    }, indent=2))


if __name__ == "__main__":
    main()
