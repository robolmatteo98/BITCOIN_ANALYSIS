"""Utilities for reproducible v2 experiments.

This module centralizes random-number initialization and data fingerprints so
that the runner does not need to know how reproducibility is implemented.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Initialize Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = False
    if deterministic:
        # warn_only keeps the experiment usable if a backend has no
        # deterministic implementation for an operation used by the model.
        torch.use_deterministic_algorithms(True, warn_only=True)


def graph_fingerprint(data: Any) -> str:
    """Return a stable hash of node order, graph edges and edge attributes."""
    digest = hashlib.sha256()
    for name in data.node_names:
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
    for tensor in (data.edge_index, data.edge_attr, data.positive_edges):
        if tensor is None:
            digest.update(b"none")
            continue
        values = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()

