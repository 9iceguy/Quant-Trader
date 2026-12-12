# Quant Factor Alpha Backtester

A reproducible cross-sectional equity factor backtesting project designed for a quant finance portfolio.

## Strategy

The project ranks assets by a daily factor and builds a dollar-neutral long/short portfolio:

- Long the strongest `quantile` fraction
- Short the weakest `quantile` fraction
- Shift weights by one period to prevent same-day look-ahead
- Charge configurable basis-point transaction costs
- Compare against an equal-weight asset benchmark

The default data generator creates 50 synthetic assets over three years. It uses a persistent latent factor in the next-period return process, making the example deterministic and fully runnable offline.

## Run

```bash
python -m pip install -e ".[dev]"
factor-backtest
```

The run produces:

- `outputs/metrics.json`
- `outputs/equity_curve.png`

## Real panel CSV

Provide a CSV containing `date,ticker,close,factor`:

```bash
factor-backtest --csv examples/example_panel.csv --cost-bps 10
```

The first period is excluded from factor P&L because weights are shifted by one day. Transaction costs use the absolute dollar weight turnover multiplied by `cost_bps / 10000`.

## Tests

```bash
pytest
ruff check .
```

## Project structure

```text
src/quant_backtest/  core data, backtest, metrics, and reporting modules
tests/               focused behavioral tests
.github/workflows/   CI across supported Python versions
examples/            sample input format
```

## Validation notes

This repository demonstrates a research pipeline, not investment advice. Its synthetic generator is for reproducibility and unit testing; real-world deployment requires point-in-time survivorship-bias-free data, corporate actions, borrow constraints, market impact, slippage, and walk-forward validation.
