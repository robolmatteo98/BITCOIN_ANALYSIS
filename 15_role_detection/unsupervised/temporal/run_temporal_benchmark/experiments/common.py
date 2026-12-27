"""Utility condivise dagli esperimenti."""

from __future__ import annotations

from data import BenchmarkData


def training_report(model) -> dict:
    history = list(getattr(model, "training_history", []))
    tail = history[-5:]
    return {
        "stopped_epoch": getattr(model, "stopped_epoch", None),
        "final_train_loss": history[-1] if history else None,
        "last5_train_loss_mean": sum(tail) / len(tail) if tail else None,
        "last_train_loss_delta": (
            abs(history[-1] - history[-2]) if len(history) >= 2 else None
        ),
        "train_loss_history": history,
        "train_ema_history": list(getattr(model, "training_ema_history", [])),
    }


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
