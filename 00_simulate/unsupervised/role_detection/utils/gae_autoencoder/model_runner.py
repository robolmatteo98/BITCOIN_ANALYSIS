"""Training e inferenza condivisi dalle pipeline base normal e temporal."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from role_detection.utils.random_utils import set_seed

def train_and_encode_models(
    data: Any,
    seed: int,
    train_fn: Callable[..., Any],
    extra_data: Any | None = None,
    encode_fn: Callable[[Any, Any], Any] | None = None,
    architectures: Iterable[str] = ("gcn", "gat"),
):
    """Addestra le architetture richieste e calcola i relativi embedding.

    ``train_fn`` e ``encode_fn`` permettono di riutilizzare questo runner sia
    per la v1 node-only sia per la v2 edge-aware.
    """
    if encode_fn is None:
        encode_fn = lambda model, graph: model.encode(graph.X, graph.P)

    results = {}
    for model_name in architectures:

        set_seed(seed)
        model = train_fn(data, architecture=model_name)

        model.eval()

        with torch.no_grad():
            embeddings = encode_fn(model, data)
            extra_embeddings = None
            if extra_data is not None:
                extra_embeddings = encode_fn(model, extra_data)

        results[model_name] = {
            "model": model,
            "embeddings": embeddings,
            "extra_embeddings": extra_embeddings,
        }

    return results
