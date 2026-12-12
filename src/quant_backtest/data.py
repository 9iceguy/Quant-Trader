from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_panel(
    n_assets: int = 50,
    n_days: int = 756,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate an offline panel with a known predictive momentum signal.

    The lagged cross-sectional factor is intentionally used in the next day's
    return process, while the factor score at time t is shifted to t+1 in the
    backtest. This makes the example reproducible and avoids look-ahead bias.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    assets = [f"Asset_{i:02d}" for i in range(n_assets)]

    latent = rng.normal(0.0, 0.4, size=(n_days, n_assets))
    latent = pd.DataFrame(latent, index=dates, columns=assets).ewm(alpha=0.12).mean()
    market = rng.normal(0.00015, 0.007, size=n_days)

    prev_factor = latent.shift(1).fillna(0.0).to_numpy()
    idiosyncratic = rng.normal(0.0, 0.008, size=(n_days, n_assets))
    daily_returns = (
        0.00020
        + prev_factor * 0.00180
        + market[:, None] * 0.25
        + idiosyncratic
    )

    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(daily_returns, axis=0)),
        index=dates,
        columns=assets,
    )
    close_long = prices.rename_axis(index="date").reset_index().melt(
        id_vars="date",
        var_name="ticker",
        value_name="close",
    )
    factor_long = latent.rename_axis(index="date").reset_index().melt(
        id_vars="date",
        var_name="ticker",
        value_name="factor",
    )
    panel = (
        close_long.merge(factor_long, on=["date", "ticker"], validate="one_to_one")
        .set_index(["date", "ticker"])
        .sort_index()
    )
    return panel


def load_panel_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with date, ticker, close, and factor columns."""
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "ticker", "close", "factor"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame.dropna(subset=["close", "factor"])
    if (frame["close"] <= 0).any():
        raise ValueError("close prices must be positive")
    return frame.set_index(["date", "ticker"]).sort_index()
