"""Costruisce e analizza il grafo interno degli address di un wallet.

Il modulo è intenzionalmente indipendente dalla role detection. Usa il mapping
wallet già prodotto dal preprocessing e separa le transazioni interne al wallet
dalle interazioni con l'esterno. Ogni split viene caricato separatamente per
conservare una semantica temporale e non introdurre leakage.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import psycopg2
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAPPING_DIR = PROJECT_ROOT / "07_reports" / "wallet_clustering" / "entity_clustering"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "07_reports" / "pre-processing" / "wallet_internal_graph"


def database_parameters(database: str | None) -> dict[str, object]:
    load_dotenv(PROJECT_ROOT / ".env")
    selected_database = database or os.getenv("DB_NAME")
    required = ("DB_USER", "DB_PASSWORD", "DB_HOST", "DB_PORT")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"variabili mancanti nel .env: {', '.join(missing)}")
    if not selected_database:
        raise RuntimeError("specificare --database oppure configurare DB_NAME")
    return {
        "dbname": selected_database,
        "user": os.getenv("DB_USER"),
        "password": os.getenv("DB_PASSWORD"),
        "host": os.getenv("DB_HOST"),
        "port": int(os.getenv("DB_PORT")),
    }


def load_wallet_addresses(mapping_dir: Path, split: str, wallet_id: str) -> set[str]:
    path = mapping_dir / split / "address_to_wallet.csv"
    if not path.exists():
        raise FileNotFoundError(f"mapping non trovato: {path}")
    addresses: set[str] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("wallet_id") == wallet_id:
                addresses.add(row["address"])
    if not addresses:
        raise ValueError(f"wallet {wallet_id} non trovato nello split {split}: {path}")
    return addresses


def load_flows(
    database: str | None,
    addresses: set[str],
) -> list[tuple[int, str | None, str | None, float, int | None]]:
    with psycopg2.connect(**database_parameters(database)) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT txid, from_address, to_address,
                       COALESCE(flow_amount, 0)::double precision, time
                FROM flows_view
                WHERE from_address = ANY(%s) OR to_address = ANY(%s)
                ORDER BY time NULLS LAST, txid
                """,
                (list(addresses), list(addresses)),
            )
            return cursor.fetchall()


def safe_float(value: Any) -> float:
    return float(value or 0.0)


def percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    """Restituisce ranghi [0, 1], robusti anche con valori tutti uguali."""
    if not values:
        return {}
    if len(set(values.values())) == 1:
        return {key: 0.5 for key in values}
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    if len(ordered) == 1:
        return {ordered[0][0]: 1.0}
    return {
        key: index / (len(ordered) - 1)
        for index, (key, _value) in enumerate(ordered)
    }


def analyze_wallet(
    wallet_id: str,
    split: str,
    addresses: set[str],
    flows: list[tuple[int, str | None, str | None, float, int | None]],
) -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]],
    dict[str, Any], list[dict[str, Any]],
]:
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(addresses))

    node_stats: dict[str, dict[str, float | int]] = {
        address: {
            "internal_in_count": 0,
            "internal_out_count": 0,
            "internal_in_amount": 0.0,
            "internal_out_amount": 0.0,
            "external_in_count": 0,
            "external_out_count": 0,
            "external_in_amount": 0.0,
            "external_out_amount": 0.0,
            "external_counterparty_count": 0,
        }
        for address in addresses
    }
    counterparties: dict[str, set[str]] = defaultdict(set)
    timestamps_by_address: dict[str, list[int]] = defaultdict(list)
    timeline: dict[str, dict[str, float | int]] = {}
    internal_txids: set[int] = set()
    external_txids: set[int] = set()

    for txid, source, target, amount, timestamp in flows:
        source_inside = source in addresses if source else False
        target_inside = target in addresses if target else False
        amount = safe_float(amount)
        if timestamp is not None:
            day = dt.datetime.fromtimestamp(timestamp, dt.timezone.utc).date().isoformat()
            row = timeline.setdefault(day, {
                "date": day,
                "internal_flow_count": 0,
                "internal_amount": 0.0,
                "external_in_count": 0,
                "external_in_amount": 0.0,
                "external_out_count": 0,
                "external_out_amount": 0.0,
            })
        else:
            row = None
        for address in (source if source_inside else None, target if target_inside else None):
            if address is not None and timestamp is not None:
                timestamps_by_address[address].append(timestamp)
        if source_inside and target_inside:
            internal_txids.add(txid)
            assert source is not None and target is not None
            if graph.has_edge(source, target):
                edge = graph[source][target]
                edge["flow_count"] += 1
                edge["total_amount"] += amount
                edge["txids"].append(txid)
            else:
                graph.add_edge(
                    source,
                    target,
                    flow_count=1,
                    total_amount=amount,
                    first_time=timestamp,
                    last_time=timestamp,
                    txids=[txid],
                )
            edge = graph[source][target]
            edge["first_time"] = min(
                value for value in (edge["first_time"], timestamp) if value is not None
            )
            edge["last_time"] = max(
                value for value in (edge["last_time"], timestamp) if value is not None
            )
            node_stats[source]["internal_out_count"] += 1
            node_stats[source]["internal_out_amount"] += amount
            node_stats[target]["internal_in_count"] += 1
            node_stats[target]["internal_in_amount"] += amount
            if row is not None:
                row["internal_flow_count"] += 1
                row["internal_amount"] += amount
        else:
            if source_inside or target_inside:
                external_txids.add(txid)
            if target_inside and target is not None:
                node_stats[target]["external_in_count"] += 1
                node_stats[target]["external_in_amount"] += amount
                if source:
                    counterparties[target].add(source)
                if row is not None:
                    row["external_in_count"] += 1
                    row["external_in_amount"] += amount
            if source_inside and source is not None:
                node_stats[source]["external_out_count"] += 1
                node_stats[source]["external_out_amount"] += amount
                if target:
                    counterparties[source].add(target)
                if row is not None:
                    row["external_out_count"] += 1
                    row["external_out_amount"] += amount

    for address in addresses:
        node_stats[address]["external_counterparty_count"] = len(counterparties[address])

    if graph.number_of_edges():
        pagerank = nx.pagerank(graph, weight="total_amount")
        betweenness = nx.betweenness_centrality(graph, weight=None, normalized=True)
        undirected = graph.to_undirected()
        communities = nx.community.louvain_communities(
            undirected, weight="total_amount", seed=42
        )
    else:
        pagerank = {address: 0.0 for address in addresses}
        betweenness = {address: 0.0 for address in addresses}
        communities = [{address} for address in sorted(addresses)]

    community_by_node: dict[str, int] = {}
    for community_id, members in enumerate(
        sorted(communities, key=lambda group: min(group) if group else "")
    ):
        for address in members:
            community_by_node[address] = community_id

    edge_rows: list[dict[str, Any]] = []
    for source, target, data in graph.edges(data=True):
        edge_rows.append({
            "source": source,
            "target": target,
            "flow_count": int(data["flow_count"]),
            "total_amount": safe_float(data["total_amount"]),
            "first_time": data["first_time"],
            "last_time": data["last_time"],
            "txids": ",".join(str(txid) for txid in data["txids"]),
        })

    node_rows: list[dict[str, Any]] = []
    for address in sorted(addresses):
        stats = node_stats[address]
        internal_degree = int(graph.degree(address))
        node_rows.append({
            "address": address,
            "community_id": community_by_node.get(address, -1),
            "community_size": sum(
                1 for value in community_by_node.values()
                if value == community_by_node.get(address, -1)
            ),
            "internal_degree": internal_degree,
            "internal_in_degree": int(graph.in_degree(address)),
            "internal_out_degree": int(graph.out_degree(address)),
            "internal_pagerank": float(pagerank.get(address, 0.0)),
            "internal_betweenness": float(betweenness.get(address, 0.0)),
            "first_seen": min(timestamps_by_address[address], default=None),
            "last_seen": max(timestamps_by_address[address], default=None),
            "active_days": len({
                dt.datetime.fromtimestamp(value, dt.timezone.utc).date().isoformat()
                for value in timestamps_by_address[address]
            }),
            "activity_span_days": (
                (max(timestamps_by_address[address]) - min(timestamps_by_address[address])) / 86400.0
                if timestamps_by_address[address] else 0.0
            ),
            **stats,
        })

    throughput = {
        row["address"]: float(row["external_in_count"] + row["external_out_count"])
        for row in node_rows
    }
    counterparty_rank = percentile_ranks({
        row["address"]: float(row["external_counterparty_count"])
        for row in node_rows
    })
    throughput_rank = percentile_ranks(throughput)
    span_rank = percentile_ranks({
        row["address"]: float(row["activity_span_days"])
        for row in node_rows
    })
    pagerank_rank = percentile_ranks({
        row["address"]: float(row["internal_pagerank"])
        for row in node_rows
    })
    for row in node_rows:
        incoming = float(row["external_in_count"])
        outgoing = float(row["external_out_count"])
        balance = min(incoming, outgoing) / max(incoming, outgoing) if max(incoming, outgoing) else 0.0
        row["external_flow_balance"] = balance
        row["suspicion_score"] = round(
            0.35 * throughput_rank[row["address"]]
            + 0.25 * counterparty_rank[row["address"]]
            + 0.15 * balance
            + 0.10 * span_rank[row["address"]]
            + 0.15 * pagerank_rank[row["address"]],
            6,
        )
    node_rows.sort(key=lambda row: (-float(row["suspicion_score"]), row["address"]))

    internal_flow_count = sum(int(row["flow_count"]) for row in edge_rows)
    external_flow_count = len(flows) - internal_flow_count
    summary = {
        "wallet_id": wallet_id,
        "split": split,
        "address_count": len(addresses),
        "active_internal_address_count": sum(1 for address in addresses if graph.degree(address)),
        "internal_flow_count": internal_flow_count,
        "internal_transaction_count": len(internal_txids),
        "internal_edge_count": graph.number_of_edges(),
        "external_flow_count": external_flow_count,
        "external_transaction_count": len(external_txids),
        "wallet_related_flow_count": len(flows),
        "internal_flow_ratio": internal_flow_count / len(flows) if flows else 0.0,
        "internal_density": nx.density(graph),
        "weak_component_count": nx.number_weakly_connected_components(graph),
        "strong_component_count": nx.number_strongly_connected_components(graph),
        "community_count": len(communities),
        "largest_community_size": max((len(group) for group in communities), default=0),
        "reciprocal_edge_ratio": (
            float(nx.reciprocity(graph) or 0.0)
            if graph.number_of_edges() else 0.0
        ),
        "top_internal_pagerank_address": max(pagerank, key=pagerank.get) if pagerank else None,
        "top_internal_pagerank": max(pagerank.values(), default=0.0),
        "top_suspicious_addresses": [
            {
                "address": row["address"],
                "suspicion_score": row["suspicion_score"],
                "external_counterparty_count": row["external_counterparty_count"],
                "external_flow_balance": row["external_flow_balance"],
            }
            for row in node_rows[:10]
        ],
    }
    return (
        summary,
        node_rows,
        edge_rows,
        {str(k): sorted(v) for k, v in enumerate(communities)},
        sorted(timeline.values(), key=lambda row: row["date"]),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_result(
    output_dir: Path,
    summary: dict[str, Any],
    node_rows: list[dict[str, Any]],
    edge_rows: list[dict[str, Any]],
    communities: dict[str, Any],
    timeline_rows: list[dict[str, Any]],
    plot: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "communities.json").write_text(
        json.dumps(communities, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "nodes.csv", node_rows)
    write_csv(output_dir / "edges.csv", edge_rows)
    write_csv(output_dir / "timeline.csv", timeline_rows)
    write_csv(output_dir / "suspicious_addresses.csv", node_rows[:20])
    if plot:
        write_visualizations(output_dir, node_rows, edge_rows, timeline_rows)


def write_visualizations(
    output_dir: Path,
    node_rows: list[dict[str, Any]],
    edge_rows: list[dict[str, Any]],
    timeline_rows: list[dict[str, Any]],
) -> None:
    """Scrive una vista del grafo e una timeline dell'attività sospetta."""
    import matplotlib.pyplot as plt

    graph = nx.DiGraph()
    graph.add_nodes_from(row["address"] for row in node_rows)
    graph.add_edges_from((row["source"], row["target"]) for row in edge_rows)
    if graph.number_of_edges():
        positions = nx.spring_layout(graph, seed=42, weight=None)
        scores = {row["address"]: float(row["suspicion_score"]) for row in node_rows}
        sizes = [80 + 900 * scores.get(node, 0.0) for node in graph.nodes]
        colors = [scores.get(node, 0.0) for node in graph.nodes]
        figure, axis = plt.subplots(figsize=(14, 10))
        nx.draw_networkx_edges(graph, positions, ax=axis, alpha=0.18, arrows=True, arrowsize=5)
        nx.draw_networkx_nodes(
            graph, positions, ax=axis, node_size=sizes, node_color=colors,
            cmap="YlOrRd", vmin=0.0, vmax=1.0, linewidths=0.3,
        )
        top = sorted(node_rows, key=lambda row: -float(row["suspicion_score"]))[:10]
        labels = {row["address"]: row["address"][:8] for row in top}
        nx.draw_networkx_labels(graph, positions, labels=labels, ax=axis, font_size=7)
        figure.colorbar(
            plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(0, 1)),
            ax=axis, label="suspicion score",
        )
        axis.set_title("Grafo interno del wallet")
        axis.axis("off")
        figure.tight_layout()
        figure.savefig(output_dir / "internal_graph.png", dpi=160)
        plt.close()

    if timeline_rows:
        dates = [row["date"] for row in timeline_rows]
        incoming = [row["external_in_count"] for row in timeline_rows]
        outgoing = [row["external_out_count"] for row in timeline_rows]
        internal = [row["internal_flow_count"] for row in timeline_rows]
        plt.figure(figsize=(14, 5))
        plt.plot(dates, incoming, label="external incoming")
        plt.plot(dates, outgoing, label="external outgoing")
        plt.plot(dates, internal, label="internal")
        step = max(1, math.ceil(len(dates) / 12))
        plt.xticks(range(0, len(dates), step), dates[::step], rotation=45, ha="right")
        plt.ylabel("flow count")
        plt.title("Evoluzione temporale dei flussi")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "activity_timeline.png", dpi=160)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wallet-id", required=True)
    parser.add_argument("--database", default=None)
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=("history", "analysis", "both"), default="both")
    parser.add_argument("--no-plot", action="store_true", help="non generare i PNG")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    splits = ("history", "analysis") if args.split == "both" else (args.split,)
    for split in splits:
        addresses = load_wallet_addresses(args.mapping_dir, split, args.wallet_id)
        flows = load_flows(args.database, addresses)
        summary, node_rows, edge_rows, communities, timeline_rows = analyze_wallet(
            args.wallet_id, split, addresses, flows
        )
        output = args.output_dir / f"wallet_{args.wallet_id}" / split
        write_result(
            output, summary, node_rows, edge_rows, communities, timeline_rows,
            plot=not args.no_plot,
        )
        print(
            f"{split}: {summary['address_count']} address, "
            f"{summary['internal_edge_count']} archi interni, "
            f"{summary['internal_flow_count']} flussi interni, "
            f"{summary['community_count']} community"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
