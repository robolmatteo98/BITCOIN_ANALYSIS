"""Campionamento delle relazioni negative per il graph autoencoder."""

from __future__ import annotations

import random

import torch

def _sample_negative_edges(
    num_nodes: int,
    positive_edges: set[tuple[int, int]],
    count: int,
    seed: int,
) -> torch.Tensor:
    """Campiona negativi senza creare tutte le coppie possibili."""
    possible = num_nodes * (num_nodes - 1) - len(positive_edges)
    # Nei grafi wallet piccoli e densi le coppie negative possono essere meno
    # dei positivi. Usiamo tutte quelle disponibili invece di interrompere la
    # costruzione del grafo.
    target_count = min(count, max(possible, 0))
    if target_count == 0:
        return torch.empty((2, 0), dtype=torch.long)

    generator = random.Random(seed)
    negative: set[tuple[int, int]] = set()
    while len(negative) < target_count:
        source = generator.randrange(num_nodes)
        target = generator.randrange(num_nodes)
        pair = (source, target)
        if source != target and pair not in positive_edges:
            negative.add(pair)

    return torch.tensor(sorted(negative), dtype=torch.long).T.contiguous()


