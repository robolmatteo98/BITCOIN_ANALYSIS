"""Stability metrics for comparing v2 cluster assignments across seeds."""

from __future__ import annotations

from itertools import combinations

import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def coassignment_agreement(first: list[int], second: list[int]) -> float:
    """Compare partitions without relying on arbitrary cluster IDs."""
    if len(first) != len(second) or len(first) < 2:
        raise ValueError("le partizioni devono avere la stessa dimensione")
    first_tensor = torch.tensor(first)
    second_tensor = torch.tensor(second)
    first_same = first_tensor[:, None] == first_tensor[None, :]
    second_same = second_tensor[:, None] == second_tensor[None, :]
    upper = torch.triu(torch.ones_like(first_same, dtype=torch.bool), diagonal=1)
    return float((first_same[upper] == second_same[upper]).float().mean())


def pairwise_stability(reports: list[dict]) -> dict[str, object]:
    """Return pairwise agreements and their mean for a group of reports."""
    comparisons = []
    for first, second in combinations(reports, 2):
        comparisons.append({
            "first_seed": first["experiment"]["seed"],
            "second_seed": second["experiment"]["seed"],
            "coassignment_agreement": coassignment_agreement(
                first["assignments"], second["assignments"]
            ),
            "adjusted_rand_index": float(adjusted_rand_score(
                first["assignments"], second["assignments"]
            )),
            "normalized_mutual_information": float(normalized_mutual_info_score(
                first["assignments"], second["assignments"]
            )),
        })
    values = [item["coassignment_agreement"] for item in comparisons]
    ari_values = [item["adjusted_rand_index"] for item in comparisons]
    nmi_values = [item["normalized_mutual_information"] for item in comparisons]
    return {
        "pairwise_comparisons": comparisons,
        "mean_coassignment_agreement": sum(values) / len(values) if values else None,
        "mean_adjusted_rand_index": sum(ari_values) / len(ari_values) if ari_values else None,
        "mean_normalized_mutual_information": sum(nmi_values) / len(nmi_values) if nmi_values else None,
    }
