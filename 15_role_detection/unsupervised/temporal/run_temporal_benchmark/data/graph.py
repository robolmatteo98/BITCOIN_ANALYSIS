"""Preparazione del grafo storico e degli attributi degli archi."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .numeric import numeric_frame


EDGE_FEATURES = ["total_amount", "flow_count", "transaction_count", "mean_amount", "edge_span_seconds"]


def prepare_graph(train_graph: Path, train_nodes: pd.DataFrame):
    edges = pd.read_csv(train_graph / "edges.csv")
    index = {address: i for i, address in enumerate(train_nodes["address"].astype(str))}
    edges["from_address"] = edges["from_address"].astype(str)
    edges["to_address"] = edges["to_address"].astype(str)
    edges = edges[
        edges["from_address"].isin(index)
        & edges["to_address"].isin(index)
        & (edges["from_address"] != edges["to_address"])
    ].copy()
    pairs = [(index[a], index[b]) for a, b in zip(edges.from_address, edges.to_address)]
    edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    edge_raw = numeric_frame(edges, EDGE_FEATURES)
    edge_attr = torch.tensor(
        (edge_raw - edge_raw.mean(axis=0)) / (edge_raw.std(axis=0) + 1e-8),
        dtype=torch.float32,
    )
    return edges, edge_index, edge_attr
