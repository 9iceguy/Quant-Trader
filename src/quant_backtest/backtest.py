from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    weights: pd.DataFrame
    returns: pd.Series
    benchmark: pd.Series
    turnover: pd.Series
    costs: pd.Series


def _portfolio_weights(
    factors: pd.Series,
    quantile: float,
) -> pd.Series:
    """Cross-sectional dollar-neutral ranks: long top, short bottom."""
    clean = factors.dropna()
    if clean.nunique() < 5:
        return pd.Series(0.0, index=clean.index)

    ranks = clean.rank(method="average", pct=True)
    long_mask = ranks >= 1.0 - quantile
    short_mask = ranks <= quantile
    weights = pd.Series(0.0, index=clean.index)
    weights.loc[long_mask] = 1.0
    weights.loc[short_mask] = -1.0
    if weights.abs().sum() == 0:
        return weights

    n_long = int(long_mask.sum())
    n_short = int(short_mask.sum())
    if n_long:
        weights.loc[long_mask] /= n_long
    if n_short:
        weights.loc[short_mask] /= n_short
    weights.loc[weights > 0] /= weights[weights > 0].sum()
    weights.loc[weights < 0] /= -weights[weights < 0].sum()
    return weights


def backtest(
    panel: pd.DataFrame,
    quantile: float = 0.20,
    transaction_cost_bps: float = 10.0,
) -> BacktestResult:
    """Run a daily cross-sectional long/short factor backtest.

    Positions use only the factor observed at or before date t and are applied
    to next-period asset returns. Weight at date t is returned for return t+1.
    """
    if not 0.0 < quantile < 0.5:
        raise ValueError("quantile must be between 0 and 0.5")
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative")
    if not {"close", "factor"}.issubset(panel.columns):
        raise ValueError("panel must contain close and factor columns")

    close = panel["close"].unstack("ticker").sort_index().ffill()
    factors = panel["factor"].unstack("ticker").sort_index()
    asset_returns = close.pct_change().fillna(0.0)

    all_weights = {}
    dates = factors.index
    for date in dates:
        all_weights[date] = _portfolio_weights(factors.loc[date], quantile)
    weights = pd.DataFrame(all_weights).T.reindex(index=asset_returns.index).fillna(0.0)
    weights = weights.reindex(columns=asset_returns.columns, fill_value=0.0)

    # No same-day look-ahead: today's signal owns tomorrow's return.
    implemented_weights = weights.shift(1).fillna(0.0)
    gross_returns = (implemented_weights * asset_returns).sum(axis=1)

    turnover = implemented_weights.diff().abs().sum(axis=1).fillna(
        implemented_weights.abs().sum(axis=1)
    )
    cost_rate = transaction_cost_bps / 10_000.0
    costs = turnover * cost_rate
    net_returns = gross_returns - costs

    benchmark = asset_returns.mean(axis=1)
    return BacktestResult(
        weights=implemented_weights,
        returns=net_returns,
        benchmark=benchmark,
        turnover=turnover,
        costs=costs,
    )
