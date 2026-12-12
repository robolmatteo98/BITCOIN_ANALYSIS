"""Costruzione della matrice di propagazione GCN."""

from __future__ import annotations

import torch

def _build_propagation_matrix(
    pair_weights: dict[tuple[int, int], float],
    num_nodes: int,
    matrix_format: str,
) -> torch.Tensor:
    """Costruisce la matrice P densa oppure sparse per la GCN."""
    if matrix_format == "dense":
        adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)
        for (source, target), weight in pair_weights.items():
            adjacency[source, target] = weight
        propagation = adjacency.T + torch.eye(num_nodes)
        return propagation / propagation.sum(dim=1, keepdim=True)

    if matrix_format != "sparse":
        raise ValueError("matrix_format deve essere 'dense' oppure 'sparse'")

    # P[dest, source] segue la stessa orientazione della matrice densa, ma
    # conserva soltanto gli archi e i self-loop realmente presenti.
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for (source, target), weight in pair_weights.items():
        rows.append(target)
        columns.append(source)
        values.append(weight)
    for node in range(num_nodes):
        rows.append(node)
        columns.append(node)
        values.append(1.0)

    indices = torch.tensor([rows, columns], dtype=torch.long)
    sparse_matrix = torch.sparse_coo_tensor(
        indices,
        torch.tensor(values, dtype=torch.float32),
        size=(num_nodes, num_nodes),
    ).coalesce()
    row_sums = torch.sparse.sum(sparse_matrix, dim=1).to_dense()
    normalized_values = sparse_matrix.values() / row_sums[sparse_matrix.indices()[0]]
    return torch.sparse_coo_tensor(
        sparse_matrix.indices(),
        normalized_values,
        size=sparse_matrix.shape,
    ).coalesce()


