#!/usr/bin/env python3
"""Entry point della pipeline temporale di wallet/entity clustering."""

from __future__ import annotations

import argparse
from pathlib import Path

from change_address.algorithm import find_change_candidates
from data_loader import load_transactions
from entity_clustering import (
    build_entity_clusters,
    complete_mapping_with_observed_addresses,
    extend_entity_clusters,
)
from report_writer import write_coinjoin_split, write_manifest, write_split


ROOT = Path(__file__).resolve().parents[2]


def parse_arguments() -> argparse.Namespace:
    """Definisce le opzioni configurabili da terminale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", metavar="NOME_DB")
    parser.add_argument(
        "--limit", type=int, default=11000,
        help="numero di transazioni non-coinbase da includere nel campione",
    )
    parser.add_argument(
        "--start-position", type=int, default=0,
        help="numero di transazioni non-coinbase da saltare prima della finestra",
    )
    parser.add_argument(
        "--normal", action="store_true",
        help="costruisce un unico mapping sul campione completo",
    )
    parser.add_argument(
        "--fit-limit", "--history-limit", dest="fit_limit", type=int, default=8000,
        help="numero di transazioni iniziali usate per costruire il fit wallet (alias legacy: --history-limit)",
    )
    parser.add_argument("--coinjoin-threshold", type=float, default=0.75)
    parser.add_argument("--change-threshold", type=float, default=0.75)
    parser.add_argument(
        "--clustering-mode",
        choices=("naive", "conservative", "weighted"),
        default="conservative",
        help="strategia di costruzione dei wallet (default: conservative)",
    )
    parser.add_argument(
        "--min-cospend-count",
        type=int,
        default=2,
        help="co-spese minime per la modalità weighted",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "07_reports" / "wallet_clustering" / "entity_clustering",
    )
    args = parser.parse_args()
    if args.limit < 1 or args.fit_limit < 1 or args.fit_limit >= args.limit:
        parser.error("servono limit e fit-limit positivi, con fit-limit < limit")
    if args.start_position < 0:
        parser.error("start-position non può essere negativo")
    if args.min_cospend_count < 1:
        parser.error("min-cospend-count deve essere positivo")
    return args


def main() -> int:
    """Coordina caricamento, scoring, clustering e scrittura dei report."""
    args = parse_arguments()

    # 1. Carichiamo dalla stessa finestra temporale input, output, script type
    #    e score CoinJoin.
    inputs, outputs, coinjoin, transaction_ids, fit_ids, evaluation_ids = load_transactions(
        args.database, args.limit, args.fit_limit, args.start_position
    )

    # 2. Calcoliamo il punteggio di ogni output. Solo i candidati sopra soglia
    #    possono aggiungere un indirizzo al wallet degli input.
    changes = find_change_candidates(
        inputs,
        outputs,
        threshold=args.change_threshold,
    )

    if args.normal:
        # La modalità normale costruisce un unico mapping sul campione completo.
        # Il report viene scritto nella partizione analysis per mantenere
        # compatibilità con il caricamento delle feature della role detection.
        mapping, evidence = build_entity_clusters(
            inputs,
            changes,
            coinjoin,
            coinjoin_threshold=args.coinjoin_threshold,
            change_threshold=args.change_threshold,
            clustering_mode=args.clustering_mode,
            min_cospend_count=args.min_cospend_count,
        )
        mapping = complete_mapping_with_observed_addresses(
            mapping, inputs, outputs
        )
        write_split(args.output_dir, "analysis", mapping, evidence)
        coinjoin_reports = ROOT / "07_reports" / "pre-processing" / "coinjoin"
        write_coinjoin_split(coinjoin_reports, "analysis", coinjoin)
        write_manifest(
            args.output_dir,
            args.database,
            transaction_ids,
            [],
            transaction_ids,
            args.limit,
            start_position=args.start_position,
            requested_fit_limit=args.fit_limit,
            clustering_mode=args.clustering_mode,
            min_cospend_count=args.min_cospend_count,
        )
        print(
            f"Normal: {len(mapping)} address, "
            f"{mapping['wallet_id'].nunique() if not mapping.empty else 0} wallet"
        )
        print(f"Risultati salvati in: {args.output_dir}")
        return 0

    # 3. Separiamo rigorosamente il fit window dalla evaluation window.
    fit_ids = set(fit_ids)
    evaluation_ids = set(evaluation_ids)
    fit_inputs = inputs[inputs["tx_id"].isin(fit_ids)]
    evaluation_inputs = inputs[inputs["tx_id"].isin(evaluation_ids)]
    fit_outputs = outputs[outputs["tx_id"].isin(fit_ids)]
    evaluation_outputs = outputs[outputs["tx_id"].isin(evaluation_ids)]
    fit_changes = changes[changes["tx_id"].isin(fit_ids)]
    evaluation_changes = changes[changes["tx_id"].isin(evaluation_ids)]
    fit_coinjoin = coinjoin[coinjoin["transaction_id"].isin(fit_ids)]
    evaluation_coinjoin = coinjoin[coinjoin["transaction_id"].isin(evaluation_ids)]

    # 4. Il fit window crea gli ID seriali iniziali dei wallet.
    fit_mapping, fit_evidence = build_entity_clusters(
        fit_inputs,
        fit_changes,
        fit_coinjoin,
        coinjoin_threshold=args.coinjoin_threshold,
        change_threshold=args.change_threshold,
        clustering_mode=args.clustering_mode,
        min_cospend_count=args.min_cospend_count,
    )
    fit_mapping = complete_mapping_with_observed_addresses(
        fit_mapping, fit_inputs, fit_outputs
    )

    # 5. La evaluation window estende il mapping senza fondere
    #    retroattivamente wallet distinti quando una transazione è ambigua.
    evaluation_mapping, evaluation_evidence, conflicts = extend_entity_clusters(
        evaluation_inputs,
        evaluation_changes,
        evaluation_coinjoin,
        fit_mapping,
        coinjoin_threshold=args.coinjoin_threshold,
        change_threshold=args.change_threshold,
        clustering_mode=args.clustering_mode,
        min_cospend_count=args.min_cospend_count,
    )
    evaluation_mapping = complete_mapping_with_observed_addresses(
        evaluation_mapping, evaluation_inputs, evaluation_outputs
    )

    # 6. Salviamo i risultati in directory separate e riproducibili.
    write_split(args.output_dir, "history", fit_mapping, fit_evidence)
    write_split(
        args.output_dir,
        "analysis",
        evaluation_mapping,
        evaluation_evidence,
        conflicts,
    )
    coinjoin_reports = ROOT / "07_reports" / "pre-processing" / "coinjoin"
    write_coinjoin_split(
        coinjoin_reports, "history", fit_coinjoin
    )
    write_coinjoin_split(
        coinjoin_reports, "analysis", evaluation_coinjoin
    )
    write_manifest(
        args.output_dir,
        args.database,
        transaction_ids,
        sorted(fit_ids),
        sorted(evaluation_ids),
        args.limit,
        start_position=args.start_position,
        requested_fit_limit=args.fit_limit,
        clustering_mode=args.clustering_mode,
        min_cospend_count=args.min_cospend_count,
    )

    print(
        f"Fit window: {len(fit_mapping)} address, "
        f"{fit_mapping['wallet_id'].nunique() if not fit_mapping.empty else 0} wallet"
    )
    print(
        f"Evaluation window: {len(evaluation_mapping)} address, "
        f"{evaluation_mapping['wallet_id'].nunique() if not evaluation_mapping.empty else 0} wallet"
    )
    print(f"Conflitti: {len(conflicts)}")
    print(f"Risultati salvati in: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
