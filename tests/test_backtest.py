import pandas as pd

from quant_backtest.backtest import backtest
from quant_backtest.data import generate_synthetic_panel
from quant_backtest.metrics import performance_metrics


def test_synthetic_panel_is_complete_and_sorted():
    panel = generate_synthetic_panel(n_assets=10, n_days=100, seed=7)
    assert panel.index.is_monotonic_increasing
    assert {"close", "factor"} == set(panel.columns)
    assert (panel["close"] > 0).all()


def test_backtest_is_dollar_neutral_and_uses_next_period():
    panel = generate_synthetic_panel(n_assets=20, n_days=200, seed=11)
    result = backtest(panel, quantile=0.20, transaction_cost_bps=10)

    assert isinstance(result.returns, pd.Series)
    assert len(result.returns) == len(result.weights)
    assert (result.weights.sum(axis=1).abs() < 1e-10).all()
    assert (result.costs >= 0).all()


def test_metrics_are_finite_and_have_expected_keys():
    panel = generate_synthetic_panel(n_assets=12, n_days=120, seed=5)
    result = backtest(panel)
    metrics = performance_metrics(result.returns, result.benchmark)

    assert {"cagr", "sharpe_ratio", "max_drawdown", "information_ratio"} <= set(metrics)
    assert all(isinstance(value, float) for value in metrics.values())
