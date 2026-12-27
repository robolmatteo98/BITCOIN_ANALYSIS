"""Metriche topologiche del grafo address-address."""

from __future__ import annotations

import networkx as nx
import pandas as pd


def build_graph(flows: pd.DataFrame, grouped: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(set(flows.from_address) | set(flows.to_address)))
    for row in grouped.itertuples(index=False):
        graph.add_edge(
            str(row.from_address),
            str(row.to_address),
            weight=float(row.total_amount),
            flow_count=int(row.flow_count),
        )
    return graph


def calculate_graph_metrics(
    graph: nx.DiGraph,
    betweenness_k: int | None,
    advanced_topology: bool = False,
) -> dict[str, dict]:
    # Gli auto-flussi restano negli edge aggregati, ma non rappresentano
    # connessioni tra nodi distinti e fanno fallire k-core/clustering.
    topology_graph = graph.copy()
    topology_graph.remove_edges_from(nx.selfloop_edges(topology_graph))
    undirected = topology_graph.to_undirected()
    if advanced_topology and topology_graph.number_of_edges():
        pagerank = nx.pagerank(topology_graph, weight="weight")
    else:
        pagerank = {}
    if advanced_topology and graph.number_of_edges():
        if betweenness_k is not None and betweenness_k < 1:
            raise ValueError("betweenness-k deve essere positivo")
        betweenness = nx.betweenness_centrality(
            undirected,
            normalized=True,
            k=betweenness_k,
            seed=42,
        )
    else:
        betweenness = {}
    if advanced_topology:
        kcore = nx.core_number(undirected) if topology_graph.number_of_edges() else {node: 0 for node in graph}
        clustering = nx.clustering(undirected, weight="weight") if graph.number_of_edges() else {}
        component_sizes = {
            node: len(component)
            for component in nx.weakly_connected_components(topology_graph)
            for node in component
        }
    else:
        kcore = {}
        clustering = {}
        component_sizes = {}
    return {
        "graph": graph,
        "topology_graph": topology_graph,
        "pagerank": pagerank,
        "betweenness": betweenness,
        "kcore": kcore,
        "clustering": clustering,
        "component_sizes": component_sizes,
        "advanced_topology": advanced_topology,
    }
