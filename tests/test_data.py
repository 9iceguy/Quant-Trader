import pandas as pd
import pytest

from quant_backtest.data import load_panel_csv


def test_load_panel_csv_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2024-01-01"], "ticker": ["A"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_panel_csv(path)


def test_load_panel_csv_rejects_non_positive_prices(tmp_path):
    path = tmp_path / "bad_prices.csv"
    pd.DataFrame({
        "date": ["2024-01-01"],
        "ticker": ["A"],
        "close": [0],
        "factor": [1],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError, match="close prices must be positive"):
        load_panel_csv(path)
