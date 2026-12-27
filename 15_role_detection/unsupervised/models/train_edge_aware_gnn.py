"""GNN role-aware che usa direttamente gli attributi degli archi nel message passing."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch_geometric.nn import GINEConv


class EdgeAwareGNN(nn.Module):
    """GINE a due layeri che usa gli attributi degli archi nel message passing."""

    def __init__(
        self,
        in_channels: int,
        edge_channels: int,
        hidden: int,
        out_channels: int,
    ):
        super().__init__()
        mlp1 = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        mlp2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_channels),
        )
        self.conv1 = GINEConv(mlp1, edge_dim=edge_channels)
        self.conv2 = GINEConv(mlp2, edge_dim=edge_channels)

    def forward(self, x, edge_index, edge_attr):
        return self.conv2(F.relu(self.conv1(x, edge_index, edge_attr)), edge_index, edge_attr)


def edge_score(z: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Calcola il punteggio di compatibilità tra gli estremi di un arco."""
    return (z[edges[0]] * z[edges[1]]).sum(dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--link-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    nodes = pd.read_csv(args.graph_dir / "node_features.csv")
    edges = pd.read_csv(args.graph_dir / "edges.csv")
    addresses = nodes.address.astype(str).tolist()
    index = {address: i for i, address in enumerate(addresses)}
    edges.from_address = edges.from_address.astype(str)
    edges.to_address = edges.to_address.astype(str)
    edges = edges[edges.from_address.isin(index) & edges.to_address.isin(index)].copy()
    edges = edges[edges.from_address != edges.to_address].copy()
    edge_pairs = [(index[a], index[b]) for a, b in zip(edges.from_address, edges.to_address)]
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_names = ["total_amount", "flow_count", "transaction_count", "mean_amount", "edge_span_seconds"]
    edge_raw = edges[edge_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    edge_raw = np.sign(edge_raw) * np.log1p(np.abs(edge_raw))
    edge_raw = (edge_raw - edge_raw.mean(axis=0)) / (edge_raw.std(axis=0) + 1e-8)
    edge_attr = torch.tensor(edge_raw, dtype=torch.float32)

    feature_names = [
        column
        for column in nodes.columns
        if column not in {"address", "wallet_id"}
        and not column.startswith("wallet_")
        and not column.endswith(("_first_time", "_last_time"))
        and pd.api.types.is_numeric_dtype(nodes[column])
    ]
    raw = nodes[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    raw = np.sign(raw) * np.log1p(np.abs(raw))
    raw = (raw - raw.mean(axis=0)) / (raw.std(axis=0) + 1e-8)
    x = torch.tensor(raw, dtype=torch.float32)

    knn = NearestNeighbors(n_neighbors=min(args.neighbors + 1, len(nodes))).fit(raw)
    _, neighbors = knn.kneighbors(raw)
    graph_pairs = set(edge_pairs)
    role_pairs = []
    for source, candidates in enumerate(neighbors):
        target = next(
            (
                int(candidate)
                for candidate in candidates[1:]
                if (source, int(candidate)) not in graph_pairs
                and (int(candidate), source) not in graph_pairs
            ),
            None,
        )
        if target is not None:
            role_pairs.append((source, target))
    role_positive = torch.tensor(role_pairs, dtype=torch.long).t().contiguous()

    model = EdgeAwareGNN(x.shape[1], edge_attr.shape[1], args.hidden, args.embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(args.seed)
    model.train()
    for _ in range(args.epochs):
        optimizer.zero_grad()
        z = F.normalize(model(x, edge_index, edge_attr), dim=1)
        positive_similarity = (z[role_positive[0]] * z[role_positive[1]]).sum(dim=1)
        negative = torch.randint(len(nodes), (role_positive.shape[1],), generator=generator)
        negative_similarity = (z[role_positive[0]] * z[negative]).sum(dim=1)
        role_loss = (1.0 - positive_similarity).mean() + F.relu(negative_similarity - args.margin).mean()
        negative_edges = torch.stack(
            [
                torch.randint(
                    len(nodes), (edge_index.shape[1],), generator=generator
                ),
                torch.randint(
                    len(nodes), (edge_index.shape[1],), generator=generator
                ),
            ]
        )
        sampled_edges = torch.cat([edge_index, negative_edges], dim=1)
        labels = torch.cat([torch.ones(edge_index.shape[1]), torch.zeros(edge_index.shape[1])])
        link_loss = F.binary_cross_entropy_with_logits(edge_score(z, sampled_edges), labels)
        loss = role_loss + args.link_weight * link_loss
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        z = F.normalize(model(x, edge_index, edge_attr), dim=1).cpu().numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    embedding = pd.DataFrame(z, columns=[f"embedding_{i}" for i in range(z.shape[1])])
    pd.concat([nodes[["address"]].reset_index(drop=True), embedding], axis=1).to_csv(args.output_dir / "embeddings.csv", index=False)
    report = {
        "architecture": "edge_aware_gine",
        "positive_mode": "structural",
        "link_weight": args.link_weight,
        "epochs": args.epochs,
        "nodes": len(nodes),
        "edges": len(edge_pairs),
        "role_positive_pairs": int(role_positive.shape[1]),
        "embedding_dim": z.shape[1],
        "node_features": feature_names,
        "edge_features": edge_names,
    }
    (args.output_dir / "edge_aware_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
