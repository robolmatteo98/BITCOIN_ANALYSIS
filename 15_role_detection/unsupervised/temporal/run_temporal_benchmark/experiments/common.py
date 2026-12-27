"""Utility condivise dagli esperimenti."""

from __future__ import annotations

from data import BenchmarkData


def common_report(model: str, seed: int, clusters: int, data: BenchmarkData) -> dict:
    return {
        "model": model,
        "seed": seed,
        "clusters": clusters,
        "train_addresses": len(data.train_nodes),
        "future_addresses": len(data.future_addresses),
        "unseen_addresses": len(data.unseen),
        "future_edges_used_in_message_passing": 0,
        "frozen_assignment": True,
    }
