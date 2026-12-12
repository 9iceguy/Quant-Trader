from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backtest import backtest
from .data import generate_synthetic_panel, load_panel_csv
from .metrics import performance_metrics
from .report import write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-sectional factor backtester")
    parser.add_argument("--csv", type=Path, help="Optional panel CSV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--assets", type=int, default=50)
    parser.add_argument("--days", type=int, default=756)
    parser.add_argument("--quantile", type=float, default=0.20)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    panel = (
        load_panel_csv(args.csv)
        if args.csv
        else generate_synthetic_panel(args.assets, args.days, args.seed)
    )
    result = backtest(panel, args.quantile, args.cost_bps)
    metrics = performance_metrics(result.returns, result.benchmark)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    chart = write_report(result.returns, result.benchmark, args.output)

    print(json.dumps(metrics, indent=2))
    print(f"\nReport: {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
