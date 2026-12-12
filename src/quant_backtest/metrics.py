from __future__ import annotations

import numpy as np
import pandas as pd


def performance_metrics(
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Calculate standard annualized strategy diagnostics."""
    returns = returns.dropna().astype(float)
    if returns.empty:
        return {}

    equity = (1.0 + returns).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    n_periods = len(returns)
    cagr = float(equity.iloc[-1] ** (periods_per_year / n_periods) - 1.0)
    volatility = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = float((returns.mean() * periods_per_year) / volatility) if volatility else 0.0

    downside = returns[returns < 0]
    downside_vol = (
        float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else 0.0
    )
    sortino = (
        float(returns.mean() * periods_per_year / downside_vol) if downside_vol else 0.0
    )

    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    max_drawdown = float(drawdown.min())
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown else 0.0

    metrics = {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "win_rate": float((returns > 0).mean()),
    }

    if benchmark is not None:
        benchmark = benchmark.dropna().reindex(returns.index).fillna(0.0)
        excess = returns - benchmark
        tracking_error = float(excess.std(ddof=1) * np.sqrt(periods_per_year))
        active_return = float(excess.mean() * periods_per_year)
        metrics["information_ratio"] = (
            active_return / tracking_error if tracking_error else 0.0
        )
    return metrics
