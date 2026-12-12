"""Costruisce casi di studio address--wallet dai report della role detection."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import psycopg2
from dotenv import find_dotenv, load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_REPORT = (
    PROJECT_ROOT
    / "07_reports/unsupervised/role_detection/v1/address/"
    "report_gat_coinbase_keep_keep_gat_seed_42.json"
)
DEFAULT_MAPPING = (
    PROJECT_ROOT / "07_reports/wallet_clustering/entity_clustering/analysis/"
    "address_to_wallet.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "07_reports/unsupervised/role_detection/v1/address/"
    "case_study_address_wallet.json"
)


def _connection():
    load_dotenv(find_dotenv() or PROJECT_ROOT / ".env")
    return psycopg2.connect(
        database=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
    )


def _load_mapping(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {
                "address": row["address"],
                "wallet_id": int(row["wallet_id"]),
                "confidence": float(row.get("confidence") or 0.0),
            }
            for row in csv.DictReader(handle)
        ]


def _safe_float(value: object) -> float:
    return float(value or 0.0)


def _address_stats(rows: list[dict[str, object]], address: str) -> dict[str, object]:
    incoming = [row for row in rows if row["to_address"] == address]
    outgoing = [row for row in rows if row["from_address"] == address]
    counterparties = {
        row["from_address"] if row["to_address"] == address else row["to_address"]
        for row in incoming + outgoing
        if row["from_address"] != row["to_address"]
    }
    times = [row["time"] for row in incoming + outgoing if row["time"] is not None]
    return {
        "address": address,
        "incoming_transaction_count": len({row["txid"] for row in incoming}),
        "outgoing_transaction_count": len({row["txid"] for row in outgoing}),
        "incoming_flow_rows": len(incoming),
        "outgoing_flow_rows": len(outgoing),
        "counterparty_count": len(counterparties),
        "total_received": sum(_safe_float(row["flow_amount"]) for row in incoming),
        "total_sent": sum(_safe_float(row["flow_amount"]) for row in outgoing),
        "first_seen": min(times) if times else None,
        "last_seen": max(times) if times else None,
    }


def _wallet_stats(rows: list[dict[str, object]], members: set[str]) -> dict[str, object]:
    tx_rows: dict[object, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        tx_rows[row["txid"]].append(row)

    internal_rows = [
        row
        for row in rows
        if row["from_address"] in members and row["to_address"] in members
    ]
    external_rows = [row for row in rows if row not in internal_rows]
    internal_txids = {
        row["txid"] for row in internal_rows
    }
    external_txids = {
        txid for txid, tx_flow_rows in tx_rows.items()
        if any(
            row["from_address"] not in members or row["to_address"] not in members
            for row in tx_flow_rows
        )
    }
    return {
        "address_count": len(members),
        "transaction_count": len(tx_rows),
        "internal_transaction_count": len(internal_txids),
        "external_transaction_count": len(external_txids),
        "internal_flow_rows": len(internal_rows),
        "external_flow_rows": len(external_rows),
        "internal_amount": sum(_safe_float(row["flow_amount"]) for row in internal_rows),
        "external_amount": sum(_safe_float(row["flow_amount"]) for row in external_rows),
    }


def build_case_study(report_path: Path, mapping_path: Path) -> dict[str, object]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    mapping = _load_mapping(mapping_path)
    by_address = {row["address"]: row for row in mapping}
    by_wallet: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in mapping:
        by_wallet[int(row["wallet_id"])].append(row)

    selected = []
    for cluster_id, role_data in report["roles"].items():
        if cluster_id == "-1":
            continue
        address = role_data["representative"]
        if address not in by_address:
            raise ValueError(f"rappresentante non presente nel mapping: {address}")
        selected.append((cluster_id, role_data, address))

    cases = []
    with _connection() as connection:
        with connection.cursor() as cursor:
            for cluster_id, role_data, address in selected:
                wallet_id = int(by_address[address]["wallet_id"])
                members = by_wallet[wallet_id]
                member_addresses = {row["address"] for row in members}
                cursor.execute(
                    """
                    SELECT from_address, to_address, flow_amount, time, txid
                    FROM flows_view
                    WHERE from_address = ANY(%s) OR to_address = ANY(%s)
                    """,
                    (list(member_addresses), list(member_addresses)),
                )
                columns = [description[0] for description in cursor.description]
                rows = [dict(zip(columns, values)) for values in cursor.fetchall()]
                confidence = [row["confidence"] for row in members]
                cases.append({
                    "cluster": int(cluster_id),
                    "role": role_data["role"],
                    "representative_address": address,
                    "role_evidence": role_data.get("evidence", {}),
                    "wallet_id": wallet_id,
                    "wallet_confidence_mean": mean(confidence) if confidence else 0.0,
                    "wallet_members": sorted(member_addresses),
                    "wallet": _wallet_stats(rows, member_addresses),
                    "representative_address_stats": _address_stats(rows, address),
                })

    return {
        "source_report": str(report_path),
        "source_mapping": str(mapping_path),
        "graph_mode": report["experiment"].get("graph_mode"),
        "coinbase_mode": report["experiment"].get("coinbase_mode"),
        "architecture": report["experiment"].get("architecture"),
        "seed": report["experiment"].get("seed"),
        "limit": report["experiment"].get("limit"),
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build_case_study(args.report, args.mapping)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    for case in result["cases"]:
        wallet = case["wallet"]
        print(
            f"{case['role']}: {case['representative_address']} -> "
            f"wallet {case['wallet_id']} | address={wallet['address_count']} "
            f"internal_tx={wallet['internal_transaction_count']} "
            f"external_tx={wallet['external_transaction_count']}"
        )
    print(f"Caso di studio salvato in: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
