"""Confronto address-level tra mapping e ruoli prodotti da più modalità."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure


def load_address_roles(mapping_path: Path, assignments_path: Path) -> pd.Series:
    mapping = pd.read_csv(mapping_path, dtype={"address": str})
    assignments = pd.read_csv(assignments_path, dtype={"address": str})
    mapping["wallet"] = mapping["wallet_id"].map(lambda value: f"wallet_{int(value)}")
    wallet_to_cluster = assignments.set_index("address")["cluster"]
    mapping["cluster"] = mapping["wallet"].map(wallet_to_cluster)
    mapping = mapping.dropna(subset=["cluster"]).drop_duplicates("address")
    return mapping.set_index("address")["cluster"].astype(int)


def aligned_changed_share(left: np.ndarray, right: np.ndarray) -> float:
    """Confronta le etichette dopo un allineamento ottimo dei cluster."""
    left_values = sorted(np.unique(left))
    right_values = sorted(np.unique(right))
    contingency = np.zeros((len(left_values), len(right_values)), dtype=int)
    left_index = {value: index for index, value in enumerate(left_values)}
    right_index = {value: index for index, value in enumerate(right_values)}
    for left_value, right_value in zip(left, right):
        contingency[left_index[left_value], right_index[right_value]] += 1
    rows, columns = linear_sum_assignment(-contingency)
    alignment = {
        right_values[column]: left_values[row]
        for row, column in zip(rows, columns)
    }
    aligned = np.array([alignment.get(value, None) for value in right], dtype=object)
    return float(np.mean(aligned != left))


def compare_modes(
    mode_inputs: dict[str, tuple[Path, Path]],
    output_path: Path,
) -> pd.DataFrame:
    roles = {
        name: load_address_roles(mapping, assignments)
        for name, (mapping, assignments) in mode_inputs.items()
    }
    common_addresses = sorted(set.intersection(*(set(values.index) for values in roles.values())))
    if not common_addresses:
        raise ValueError("nessun indirizzo comune tra i mapping forniti")

    rows = []
    names = sorted(roles)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            left_labels = roles[left].loc[common_addresses].to_numpy()
            right_labels = roles[right].loc[common_addresses].to_numpy()
            _, _, v_measure = homogeneity_completeness_v_measure(left_labels, right_labels)
            rows.append({
                "left_mode": left,
                "right_mode": right,
                "common_addresses": len(common_addresses),
                "ari": float(adjusted_rand_score(left_labels, right_labels)),
                "v_measure": float(v_measure),
                "changed_address_share": aligned_changed_share(left_labels, right_labels),
            })
    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ("naive", "conservative", "weighted"):
        parser.add_argument(f"--{mode}-mapping", type=Path, required=True)
        parser.add_argument(f"--{mode}-assignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_modes(
        {
            "naive": (args.naive_mapping, args.naive_assignments),
            "conservative": (args.conservative_mapping, args.conservative_assignments),
            "weighted": (args.weighted_mapping, args.weighted_assignments),
        },
        args.output,
    )
    print(result.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()

