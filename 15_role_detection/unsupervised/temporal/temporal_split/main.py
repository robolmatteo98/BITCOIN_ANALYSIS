"""Divide una finestra di flussi in train/evaluation secondo il tempo."""

from __future__ import annotations

import json

from cli import parse_args
from split import build_report, load_flows, split_flows


def main() -> None:
    args = parse_args()
    flows = load_flows(args.input_dir)
    train, evaluation, cutoff = split_flows(flows, args.train_fraction)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(args.output_dir / "train_flows.csv", index=False)
    evaluation.to_csv(args.output_dir / "evaluation_flows.csv", index=False)

    report = build_report(train, evaluation, args.train_fraction, cutoff)
    (args.output_dir / "temporal_split.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()