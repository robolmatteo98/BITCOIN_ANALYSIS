"""Allena GCN, GraphSAGE o GAT con link reconstruction non supervisionata."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


STRUCTURAL_FEATURES = [
    "total_degree",
    "pagerank",
    "betweenness",
    "kcore",
    "clustering_coefficient",
    "component_size",
]


class Encoder(nn.Module):
    """Encoder a due layeri per la ricostruzione degli archi."""

    def __init__(
        self, architecture: str, in_channels: int, hidden: int, out_channels: int
    ):
        super().__init__()
        self.architecture = architecture
        conv = {"gcn": GCNConv, "graphsage": SAGEConv, "gat": GATConv}[architecture]
        kwargs = {"heads": 2, "concat": False} if architecture == "gat" else {}
        self.conv1 = conv(in_channels, hidden, **kwargs)
        self.conv2 = conv(hidden, out_channels, **kwargs)

    def forward(self, x, edge_index):
        return self.conv2(F.relu(self.conv1(x, edge_index)), edge_index)


def sample_negative(
    num_nodes: int,
    positive: set[tuple[int, int]],
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Campiona archi negativi che non appartengono al grafo osservato."""
    values: list[tuple[int, int]] = []
    while len(values) < count:
        src = torch.randint(num_nodes, (count * 2,), generator=generator)
        dst = torch.randint(num_nodes, (count * 2,), generator=generator)
        for a, b in zip(src.tolist(), dst.tolist()):
            if a != b and (a, b) not in positive:
                values.append((a, b))
                if len(values) >= count:
                    break
    return torch.tensor(values, dtype=torch.long).t().contiguous()


def score(z: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Calcola il prodotto scalare tra gli embedding degli estremi."""
    return (z[edges[0]] * z[edges[1]]).sum(dim=1)


def parse_args() -> argparse.Namespace:
    """Legge i parametri della baseline GNN standard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        choices=["gcn", "graphsage", "gat"],
        default="graphsage",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--feature-mode",
        choices=["all", "transactional", "structural"],
        default="all",
    )
    return parser.parse_args()


def select_features(nodes: pd.DataFrame, mode: str) -> list[str]:
    """Seleziona le feature numeriche coerenti con la modalità richiesta."""
    candidates = [
        column
        for column in nodes.columns
        if column not in {"address", "wallet_id"}
        and not column.endswith(("_first_time", "_last_time"))
        and pd.api.types.is_numeric_dtype(nodes[column])
    ]
    if mode == "structural":
        return [column for column in STRUCTURAL_FEATURES if column in nodes]
    if mode == "transactional":
        return [column for column in candidates if column not in STRUCTURAL_FEATURES]
    return candidates


def main() -> None:
    args = parse_args()

    # Il seed comune rende confrontabili le diverse architetture e repliche.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    nodes = pd.read_csv(args.graph_dir / "node_features.csv")
    edges = pd.read_csv(args.graph_dir / "edges.csv")
    addresses = nodes["address"].astype(str).tolist()
    index = {address: i for i, address in enumerate(addresses)}
    valid_edges = edges[
        edges.from_address.astype(str).isin(index)
        & edges.to_address.astype(str).isin(index)
    ].copy()
    edge_pairs = [
        (index[str(source)], index[str(target)])
        for source, target in zip(
            valid_edges.from_address, valid_edges.to_address
        )
        if str(source) != str(target)
    ]
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    positive = set(edge_pairs)
    feature_names = select_features(nodes, args.feature_mode)
    raw = nodes[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    x = torch.tensor(np.sign(raw) * np.log1p(np.abs(raw)), dtype=torch.float32)
    model = Encoder(args.architecture, x.shape[1], args.hidden, args.embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(args.seed)
    model.train()
    for _ in range(args.epochs):
        optimizer.zero_grad()
        z = model(x, edge_index)
        negative = sample_negative(len(nodes), positive, len(edge_pairs), generator)
        logits = torch.cat([score(z, edge_index), score(z, negative)])
        labels = torch.cat([torch.ones(len(edge_pairs)), torch.zeros(len(edge_pairs))])
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        z = model(x, edge_index).cpu().numpy()
    negative = sample_negative(len(nodes), positive, len(edge_pairs), generator)
    with torch.no_grad():
        scores = torch.sigmoid(torch.cat([score(torch.tensor(z), edge_index), score(torch.tensor(z), negative)])).numpy()
    labels = np.r_[np.ones(len(edge_pairs)), np.zeros(len(edge_pairs))]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    embedding = pd.DataFrame(z, columns=[f"embedding_{i}" for i in range(z.shape[1])])
    pd.concat([nodes[["address"]].reset_index(drop=True), embedding], axis=1).to_csv(args.output_dir / "embeddings.csv", index=False)
    report = {
        "architecture": args.architecture,
        "feature_mode": args.feature_mode,
        "epochs": args.epochs,
        "nodes": len(nodes),
        "edges": len(edge_pairs),
        "embedding_dim": z.shape[1],
        "link_auc": float(roc_auc_score(labels, scores)),
        "link_average_precision": float(average_precision_score(labels, scores)),
        "feature_names": feature_names,
    }
    (args.output_dir / "gnn_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
