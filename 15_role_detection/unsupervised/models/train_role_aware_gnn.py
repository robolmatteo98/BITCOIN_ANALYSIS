"""GNN role-aware con coppie positive basate sulla similarità strutturale."""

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
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


MINIMAL_FEATURES = [
    "out_flow_count",
    "in_flow_count",
    "out_volume",
    "in_volume",
    "out_counterparties",
    "in_counterparties",
    "total_degree",
    "volume_net",
    "in_out_ratio",
]


class RoleAwareGNN(nn.Module):
    """Encoder GNN role-aware con backbone GCN, GAT oppure GraphSAGE."""

    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        architecture: str = "graphsage",
        edge_dim: int = 0,
        mpnn_aggregation: str = "mean",
    ):
        super().__init__()
        if architecture == "gcn":
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, out_channels)
        elif architecture == "gat":
            self.conv1 = GATConv(in_channels, hidden, heads=1, concat=False)
            self.conv2 = GATConv(hidden, out_channels, heads=1, concat=False)
        elif architecture == "graphsage":
            self.conv1 = SAGEConv(in_channels, hidden)
            self.conv2 = SAGEConv(hidden, out_channels)
        elif architecture == "mpnn":
            if edge_dim < 1:
                raise ValueError("MPNN richiede edge_dim positivo")
            self.mpnn_aggregation = mpnn_aggregation
            self.message1 = nn.Sequential(
                nn.Linear(in_channels * 2 + edge_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            self.update1 = nn.Sequential(nn.Linear(in_channels + hidden, hidden), nn.ReLU())
            self.message2 = nn.Sequential(
                nn.Linear(hidden * 2 + edge_dim, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels),
            )
            self.update2 = nn.Sequential(nn.Linear(hidden + out_channels, out_channels), nn.ReLU())
        else:
            raise ValueError("architecture deve essere gcn, gat, graphsage oppure mpnn")
        self.architecture = architecture

    @staticmethod
    def _mpnn_layer(x, edge_index, edge_attr, message, update, aggregation):
        target, source = edge_index
        pair = torch.cat([x[target], x[source], edge_attr], dim=1)
        messages = message(pair)
        aggregated = torch.zeros(
            (x.shape[0], messages.shape[1]), dtype=x.dtype, device=x.device
        )
        aggregated.index_add_(0, target, messages)
        if aggregation == "mean":
            degree = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
            degree.index_add_(0, target, torch.ones_like(target, dtype=x.dtype))
            aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(1)
        return update(torch.cat([x, aggregated], dim=1))

    def forward(self, x, edge_index, edge_attr=None):
        if self.architecture == "mpnn":
            if edge_attr is None:
                raise ValueError("MPNN richiede edge_attr")
            hidden = self._mpnn_layer(
                x, edge_index, edge_attr, self.message1, self.update1,
                self.mpnn_aggregation,
            )
            return self._mpnn_layer(
                hidden, edge_index, edge_attr, self.message2, self.update2,
                self.mpnn_aggregation,
            )
        return self.conv2(F.relu(self.conv1(x, edge_index)), edge_index)


def select_features(nodes: pd.DataFrame, mode: str) -> tuple[list[str], list[int]]:
    """Seleziona le feature e assegna a ciascuna il relativo blocco semantico."""
    excluded = {"address", "wallet_id"}
    candidates = [
        column
        for column in nodes.columns
        if column not in excluded
        and not column.endswith(("_first_time", "_last_time"))
        and pd.api.types.is_numeric_dtype(nodes[column])
    ]
    structural = [
        column
        for column in candidates
        if not column.startswith(("behavior_", "wallet_"))
    ]
    behavior = [column for column in candidates if column.startswith("behavior_")]
    wallet = [column for column in candidates if column.startswith("wallet_")]
    if mode == "minimal":
        names = [column for column in MINIMAL_FEATURES if column in structural]
    elif mode == "compact":
        behavior = [
            column
            for column in behavior
            if any(
                token in column
                for token in (
                    "many_to_one",
                    "one_to_many",
                    "many_to_many",
                    "active_days",
                    "interarrival",
                    "coinbase",
                    "in_out_ratio",
                )
            )
        ]
        names = structural + behavior
    else:
        names_by_mode = {
            "structural": structural,
            "behavior": behavior,
            "wallet": wallet,
            "structural_behavior": structural + behavior,
            "structural_wallet": structural + wallet,
            "all": structural + behavior + wallet,
        }
        names = names_by_mode[mode]
    groups = [
        0 if column in structural else 1 if column in behavior else 2
        for column in names
    ]
    return names, groups


def edge_score(z: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Calcola il punteggio di compatibilità tra due nodi."""
    return (z[edges[0]] * z[edges[1]]).sum(dim=1)


def parse_args() -> argparse.Namespace:
    """Legge i parametri del training role-aware."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        choices=["gcn", "gat", "graphsage", "mpnn"],
        default="graphsage",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--link-weight", type=float, default=0.2)
    parser.add_argument("--mpnn-aggregation", choices=["sum", "mean"], default="mean")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--positive-mode", choices=["structural", "random"], default="structural")
    parser.add_argument(
        "--feature-mode",
        choices=[
            "minimal",
            "compact",
            "structural",
            "behavior",
            "wallet",
            "structural_behavior",
            "structural_wallet",
            "all",
        ],
        default="compact",
    )
    parser.add_argument("--behavior-weight", type=float, default=0.5)
    parser.add_argument("--wallet-weight", type=float, default=0.0)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    """Imposta il seed delle librerie usate dal training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_role_pairs(
    values: np.ndarray,
    positive_edges: set[tuple[int, int]],
    neighbors: int,
    mode: str,
) -> list[tuple[int, int]]:
    """Costruisce coppie strutturali o coppie random per il placebo."""
    if mode == "structural":
        knn = NearestNeighbors(
            n_neighbors=min(neighbors + 1, len(values))
        ).fit(values)
        _, nearest = knn.kneighbors(values)
        pairs = []
        for source, candidates in enumerate(nearest):
            selected = next(
                (
                    int(target)
                    for target in candidates[1:]
                    if (source, int(target)) not in positive_edges
                    and (int(target), source) not in positive_edges
                ),
                None,
            )
            if selected is not None:
                pairs.append((source, selected))
        return pairs

    # Placebo: stesso schema di training, ma senza il contenuto strutturale
    # delle coppie positive. Le coppie adiacenti vengono escluse per mantenere
    # il confronto il più possibile coerente.
    pairs = []
    candidates = np.arange(len(values))
    for source in range(len(values)):
        outgoing = {
            target for left, target in positive_edges if left == source
        }
        incoming = {
            left for left, target in positive_edges if target == source
        }
        valid = candidates[
            (candidates != source)
            & ~np.isin(candidates, list(outgoing))
            & ~np.isin(candidates, list(incoming))
        ]
        if len(valid) == 0:
            valid = candidates[candidates != source]
        pairs.append((source, int(np.random.choice(valid))))
    return pairs


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    nodes = pd.read_csv(args.graph_dir / "node_features.csv")
    edges = pd.read_csv(args.graph_dir / "edges.csv")
    addresses = nodes["address"].astype(str).tolist()
    index = {address: i for i, address in enumerate(addresses)}
    edges["from_address"] = edges["from_address"].astype(str)
    edges["to_address"] = edges["to_address"].astype(str)
    edges = edges[
        edges["from_address"].isin(index)
        & edges["to_address"].isin(index)
        & (edges["from_address"] != edges["to_address"])
    ].copy()
    pairs = [
        (index[str(source)], index[str(target)])
        for source, target in zip(edges.from_address, edges.to_address)
        if str(source) in index
        and str(target) in index
        and str(source) != str(target)
    ]
    edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    positive_edges = set(pairs)
    edge_names = [
        "total_amount", "flow_count", "transaction_count", "mean_amount",
        "edge_span_seconds",
    ]
    edge_raw = edges[edge_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    edge_raw = np.sign(edge_raw) * np.log1p(np.abs(edge_raw))
    edge_attr = (edge_raw - edge_raw.mean(axis=0)) / (edge_raw.std(axis=0) + 1e-8)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    feature_names, feature_groups = select_features(nodes, args.feature_mode)
    raw = nodes[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    structural = np.sign(raw) * np.log1p(np.abs(raw))
    structural = (structural - structural.mean(axis=0)) / (structural.std(axis=0) + 1e-8)
    weights = np.array(
        [
            1.0
            if group == 0
            else args.behavior_weight
            if group == 1
            else args.wallet_weight
            for group in feature_groups
        ],
        dtype=float,
    )
    transformed = structural * weights
    x = torch.tensor(transformed, dtype=torch.float32)
    role_positive = build_role_pairs(
        transformed,
        positive_edges,
        args.neighbors,
        args.positive_mode,
    )
    role_positive = torch.tensor(role_positive, dtype=torch.long).t().contiguous()
    rng = torch.Generator().manual_seed(args.seed)
    model = RoleAwareGNN(
        x.shape[1], args.hidden, args.embedding_dim,
        architecture=args.architecture,
        edge_dim=edge_attr.shape[1],
        mpnn_aggregation=args.mpnn_aggregation,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    model.train()
    for _ in range(args.epochs):
        optimizer.zero_grad()
        z = F.normalize(model(x, edge_index, edge_attr), dim=1)
        positive_similarity = (z[role_positive[0]] * z[role_positive[1]]).sum(dim=1)
        negative = torch.randint(len(nodes), (role_positive.shape[1],), generator=rng)
        negative_similarity = (z[role_positive[0]] * z[negative]).sum(dim=1)
        role_loss = (1.0 - positive_similarity).mean() + F.relu(negative_similarity - args.margin).mean()
        negative_edges = torch.stack(
            [
                torch.randint(
                    len(nodes), (edge_index.shape[1],), generator=rng
                ),
                torch.randint(
                    len(nodes), (edge_index.shape[1],), generator=rng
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
        "architecture": f"role_aware_{args.architecture}",
        "positive_mode": args.positive_mode,
        "feature_mode": args.feature_mode,
        "behavior_weight": args.behavior_weight,
        "wallet_weight": args.wallet_weight,
        "epochs": args.epochs,
        "nodes": len(nodes),
        "graph_edges": len(pairs),
        "role_positive_pairs": int(role_positive.shape[1]),
        "embedding_dim": z.shape[1],
        "neighbors": args.neighbors,
        "link_weight": args.link_weight,
        "mpnn_aggregation": args.mpnn_aggregation,
        "edge_features": edge_names,
        "feature_names": feature_names,
    }
    (args.output_dir / "role_aware_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
