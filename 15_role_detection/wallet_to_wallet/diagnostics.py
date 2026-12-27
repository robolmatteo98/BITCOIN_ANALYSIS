"""Diagnostica della struttura interna dei wallet aggregati."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd

from .transform import load_address_to_wallet


def _wallet_resolver(mapping_path: Path):
    address_to_wallet = load_address_to_wallet(mapping_path)

    def resolve(value: object) -> str | None:
        if pd.isna(value):
            return None
        address = str(value)
        return address_to_wallet.get(address, f"wallet_singleton_{address}")

    return resolve


def build_wallet_diagnostics(
    address_flows: pd.DataFrame,
    wallet_flows: pd.DataFrame,
    mapping_path: Path,
) -> pd.DataFrame:
    """Calcola metriche di dimensione e attività interna per wallet.

    L'attività interna è definita in modo esplicito come flusso address-level
    con estremi appartenenti allo stesso wallet. La definizione viene salvata
    nel report per evitare di confonderla con la semplice partecipazione della
    stessa entità a una transazione.
    """
    address_flows = address_flows.copy()
    resolver = _wallet_resolver(mapping_path)
    address_flows["from_wallet"] = address_flows["from_address"].map(resolver)
    address_flows["to_wallet"] = address_flows["to_address"].map(resolver)
    address_flows["flow_amount"] = pd.to_numeric(
        address_flows["flow_amount"], errors="coerce"
    ).fillna(0.0)
    address_flows = address_flows.dropna(
        subset=["from_address", "to_address", "from_wallet", "to_wallet"]
    )

    mapping = pd.read_csv(mapping_path, dtype={"address": str})
    mapping = mapping.dropna(subset=["address", "wallet_id"]).copy()
    observed_addresses = set(address_flows["from_address"].dropna().astype(str))
    observed_addresses.update(address_flows["to_address"].dropna().astype(str))
    mapping = mapping[mapping["address"].isin(observed_addresses)].copy()
    mapping["wallet"] = mapping["wallet_id"].map(lambda value: f"wallet_{int(value)}")
    membership = mapping.groupby("wallet")["address"].nunique().rename("address_count")

    internal = address_flows[
        address_flows["from_wallet"] == address_flows["to_wallet"]
    ].copy()
    internal_pairs = internal.groupby(
        ["from_wallet", "from_address", "to_address"], as_index=False
    ).agg(flow_amount=("flow_amount", "sum"))

    rows: list[dict[str, object]] = []
    all_wallets = set(membership.index)
    all_wallets.update(address_flows["from_wallet"].dropna())
    all_wallets.update(address_flows["to_wallet"].dropna())

    for wallet in sorted(all_wallets):
        wallet_edges = internal_pairs[internal_pairs["from_wallet"] == wallet]
        wallet_internal = internal[internal["from_wallet"] == wallet]
        involved = address_flows[
            (address_flows["from_wallet"] == wallet)
            | (address_flows["to_wallet"] == wallet)
        ]
        total_amount = float(involved["flow_amount"].sum())
        internal_amount = float(wallet_internal["flow_amount"].sum())
        graph = nx.DiGraph()
        graph.add_edges_from(
            (row.from_address, row.to_address)
            for row in wallet_edges.itertuples(index=False)
            if row.from_address != row.to_address
        )
        components = list(nx.weakly_connected_components(graph))
        active_nodes = graph.number_of_nodes()
        largest_component = max((len(component) for component in components), default=0)
        rows.append({
            "wallet": wallet,
            "address_count": int(membership.get(wallet, 1)),
            "transaction_count": int(involved["transaction_id"].nunique()),
            "internal_transaction_count": int(wallet_internal["transaction_id"].nunique()),
            "internal_flow_count": int(len(wallet_internal)),
            "internal_amount": internal_amount,
            "total_involved_amount": total_amount,
            "internal_activity_ratio": (
                float(wallet_internal["transaction_id"].nunique())
                / max(int(involved["transaction_id"].nunique()), 1)
            ),
            "internal_volume_ratio": internal_amount / max(total_amount, 1e-12),
            "internal_active_address_count": active_nodes,
            "internal_edge_count": int(graph.number_of_edges()),
            "internal_density": float(nx.density(graph)) if active_nodes > 1 else 0.0,
            "internal_component_count": len(components),
            "internal_largest_component_fraction": largest_component / max(active_nodes, 1),
            "internal_reciprocal_edge_ratio": float(nx.reciprocity(graph) or 0.0)
            if graph.number_of_edges() else 0.0,
            "is_singleton": int(membership.get(wallet, 1) == 1),
            "has_internal_activity": int(not wallet_internal.empty),
        })
    return pd.DataFrame(rows).sort_values("wallet").reset_index(drop=True)


def write_wallet_diagnostics(
    address_flows_path: Path,
    wallet_flows_path: Path,
    mapping_path: Path,
    output_dir: Path,
    supercluster_min_size: int = 10,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = build_wallet_diagnostics(
        pd.read_csv(address_flows_path),
        pd.read_csv(wallet_flows_path),
        mapping_path,
    )
    diagnostics.to_csv(output_dir / "wallet_diagnostics.csv", index=False)
    multi = diagnostics[diagnostics["address_count"] > 1]
    superclusters = diagnostics[
        diagnostics["address_count"] >= supercluster_min_size
    ]
    total_addresses = int(diagnostics["address_count"].sum())
    supercluster_curve = {}
    for threshold in (10, 50, 100):
        selected = diagnostics[diagnostics["address_count"] >= threshold]
        supercluster_curve[str(threshold)] = {
            "wallet_count": int(len(selected)),
            "address_count": int(selected["address_count"].sum()),
            "address_share": float(
                selected["address_count"].sum() / max(total_addresses, 1)
            ),
        }
    summary = {
        "wallet_count": int(len(diagnostics)),
        "singleton_count": int(diagnostics["is_singleton"].sum()),
        "multi_address_count": int(len(multi)),
        "multi_address_without_internal_count": int(
            (multi["has_internal_activity"] == 0).sum()
        ),
        "multi_address_without_internal_ratio": float(
            (multi["has_internal_activity"] == 0).mean()
        ) if len(multi) else 0.0,
        "wallets_with_internal_activity_count": int(
            diagnostics["has_internal_activity"].sum()
        ),
        "largest_wallet_address_count": int(
            diagnostics["address_count"].max() if len(diagnostics) else 0
        ),
        "supercluster_min_address_count": supercluster_min_size,
        "supercluster_count": int(len(superclusters)),
        "supercluster_address_count": int(superclusters["address_count"].sum()),
        "supercluster_address_share": float(
            superclusters["address_count"].sum() / max(total_addresses, 1)
        ),
        "supercluster_curve": supercluster_curve,
        "internal_definition": (
            "address-level flow whose source and destination resolve to the same wallet"
        ),
    }
    (output_dir / "wallet_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return diagnostics

