"""Preparazione finale di dati, tensori e indici del benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .graph import prepare_graph
from .numeric import numeric_frame
from .population import load_temporal_population


@dataclass
class BenchmarkData:
    train_nodes: pd.DataFrame
    future_addresses: list[str]
    unseen: list[str]
    train_values: np.ndarray
    evaluation_values: np.ndarray
    train_x: torch.Tensor
    evaluation_x: torch.Tensor
    eval_positions: list[int]
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    evaluation_base: pd.DataFrame


def prepare_benchmark_data(
    train_graph,
    train_flows_path,
    future_flows_path,
    feature_names: list[str],
    population: str,
) -> BenchmarkData:
    train_nodes, _, _, future_addresses, unseen, evaluation_nodes = load_temporal_population(
        train_graph,
        train_flows_path,
        future_flows_path,
        feature_names,
        population,
    )
    _, edge_index, edge_attr = prepare_graph(train_graph, train_nodes)
    train_raw = numeric_frame(train_nodes, feature_names)
    feature_mean = train_raw.mean(axis=0)
    feature_std = train_raw.std(axis=0) + 1e-8
    train_values = (train_raw - feature_mean) / feature_std
    evaluation_raw = numeric_frame(evaluation_nodes, feature_names)
    evaluation_values = (evaluation_raw - feature_mean) / feature_std
    train_x = torch.tensor(train_values, dtype=torch.float32)

    train_index = {address: i for i, address in enumerate(train_nodes.address.astype(str))}
    unseen_index = {address: len(train_nodes) + i for i, address in enumerate(unseen)}
    eval_positions = [
        train_index[address] if address in train_index else unseen_index[address]
        for address in future_addresses
    ]
    evaluation_by_address = {
        address: evaluation_values[i]
        for i, address in enumerate(future_addresses)
    }
    eval_union_values = train_values.copy()
    for address, index in train_index.items():
        if address in evaluation_by_address:
            eval_union_values[index] = evaluation_by_address[address]
    if unseen:
        eval_union_values = np.vstack([
            eval_union_values,
            np.vstack([evaluation_by_address[address] for address in unseen]),
        ])
    evaluation_x = torch.tensor(eval_union_values, dtype=torch.float32)
    evaluation_base = pd.DataFrame({
        "address": future_addresses,
        "is_unseen": [address in set(unseen) for address in future_addresses],
    })
    return BenchmarkData(
        train_nodes=train_nodes,
        future_addresses=future_addresses,
        unseen=unseen,
        train_values=train_values,
        evaluation_values=evaluation_values,
        train_x=train_x,
        evaluation_x=evaluation_x,
        eval_positions=eval_positions,
        edge_index=edge_index,
        edge_attr=edge_attr,
        evaluation_base=evaluation_base,
    )
