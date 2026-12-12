from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def write_report(
    result_returns: pd.Series,
    benchmark: pd.Series,
    output_dir: str | Path = "outputs",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    equity = (1.0 + result_returns).cumprod()
    bench_equity = (1.0 + benchmark).cumprod()

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(equity.index, equity, label="Factor strategy", linewidth=2)
    ax.plot(bench_equity.index, bench_equity, label="Equal-weight benchmark", linewidth=1.5)
    ax.set_title("Cross-Sectional Factor Strategy")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = output_dir / "equity_curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
